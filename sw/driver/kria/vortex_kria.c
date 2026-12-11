// SPDX-License-Identifier: GPL-2.0-only OR Apache-2.0
// Copyright © 2019-2023
//
// Vortex Kria AFU driver: a platform driver for the AFU in the programmable
// logic of a Zynq UltraScale+ (KV260). Each AFU gets /dev/vortex-kria<N>.
//
// The AFU's AXI masters reach system memory through the SMMU, in one IOMMU
// domain this driver owns, where the IOVA is the device address. The runtime
// picks device addresses in [0, 4 GiB) and asks the driver to back them
// (VXK_IOC_MAP); CP-visible host memory (the command ring and DMA staging) is
// allocated by the driver at IOVAs in [4 GiB, 5 GiB) and mapped into the
// process; kernel framebuffers the display scans out sit in [5 GiB, 6 GiB)
// (vortex_kria_kms.c). mmap offset 0 is the AFU register window; device
// ranges map at VXK_MMAP_DEV + their device address. See vortex_kria_uapi.h.

#include <linux/atomic.h>
#include <linux/dma-mapping.h>
#include <linux/fs.h>
#include <linux/genalloc.h>
#include <linux/gfp.h>
#include <linux/idr.h>
#include <linux/interrupt.h>
#include <linux/io.h>
#include <linux/iommu.h>
#include <linux/list.h>
#include <linux/miscdevice.h>
#include <linux/mm.h>
#include <linux/mod_devicetable.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/of.h>
#include <linux/platform_device.h>
#include <linux/sched/signal.h>
#include <linux/slab.h>
#include <linux/uaccess.h>
#include <linux/version.h>
#include <linux/wait.h>

#include "vortex_kria_kms.h"
#include "vortex_kria_uapi.h"

#define VXK_NAME          "vortex-kria"
// Device addresses the runtime may back: below the host-memory window.
#define VXK_DEV_IOVA_END  VXK_HOST_IOVA_BASE
// Largest chunk tried per allocation (2 MiB with 4 KiB pages): large enough
// for the SMMU to use block mappings, small enough to be found under
// fragmentation.
#define VXK_CHUNK_ORDER   9
// Address width of the PS AXI slave ports the AFU masters use.
#define VXK_DMA_BITS      49

// PS AXI FIFO interface modules (AFIFM) of the ports a PL master can use:
// FPD S_AXI_HPC0, HPC1, HP0, HP1, HP2, HP3, and LPD S_AXI_LPD. Their static
// read and write QoS registers apply when the port takes no QoS from the PL.
static const u32 vxk_afifm_bases[] = {
	0xFD360000, 0xFD370000, 0xFD380000, 0xFD390000, 0xFD3A0000, 0xFD3B0000, 0xFF9B0000,
};
#define VXK_AFIFM_RDQOS   0x08
#define VXK_AFIFM_WRQOS   0x1C
#define VXK_AFIFM_QOS_MAX 0xF

static DEFINE_IDA(vxk_ida);

struct vxk_dev {
	struct device       *dev;
	struct miscdevice    misc;
	char                 name[24];
	int                  id;
	phys_addr_t          regs_phys;
	resource_size_t      regs_size;
	u32                  clock_hz;
	void __iomem        *regs;
	struct iommu_domain *domain;
	struct gen_pool     *host_iova;
	atomic_t             opened;
	atomic64_t           irq_count;
	wait_queue_head_t    irq_wait;
	struct vxk_kms      *kms;
};

// Physically contiguous pages backing part of a range, split into order-0
// pages so each can be released, and pinned by a user mapping, on its own.
struct vxk_chunk {
	struct list_head node;
	struct page     *page;
	unsigned int     order;
};

// A device range (VXK_IOC_MAP) or a host-memory buffer (VXK_IOC_HOST_ALLOC).
struct vxk_range {
	struct list_head node;
	u64              iova;
	u64              size;
	struct list_head chunks;
};

struct vxk_file {
	struct vxk_dev  *vdev;
	struct mutex     lock;
	struct list_head ranges;
	struct list_head host_bufs;
};

///////////////////////////////////////////////////////////////////////////////

static void vxk_free_chunks(struct vxk_dev *vdev, struct list_head *chunks, bool from_device)
{
	struct vxk_chunk *c, *tmp;

	list_for_each_entry_safe(c, tmp, chunks, node) {
		unsigned long n = 1ul << c->order;
		unsigned long i;

		if (from_device) {
			// Drop any cache line the CPU may hold over what the device
			// wrote, before the pages go back to the allocator.
			dma_addr_t h = dma_map_page(vdev->dev, c->page, 0, n << PAGE_SHIFT,
						    DMA_FROM_DEVICE);
			if (!dma_mapping_error(vdev->dev, h)) {
				dma_unmap_page(vdev->dev, h, n << PAGE_SHIFT, DMA_FROM_DEVICE);
			}
		}
		for (i = 0; i < n; ++i) {
			__free_page(c->page + i);
		}
		list_del(&c->node);
		kfree(c);
	}
}

// Allocates zeroed pages for `size` bytes and maps them at `iova`. No AFU
// port snoops the CPU caches (HPC0 would only with boot-firmware CCI and
// broadcast settings the Kria firmware does not make), so the pages are
// cleaned to memory once, here, and mapped non-cacheable for the device; the
// CPU maps host memory non-cacheable too (vxk_mmap_range).
static int vxk_back_range(struct vxk_dev *vdev, struct vxk_range *r)
{
	const int prot = IOMMU_READ | IOMMU_WRITE;
	u64 off = 0;
	int ret;

	while (off < r->size) {
		u64 left = (r->size - off) >> PAGE_SHIFT;
		unsigned int order = min_t(unsigned int, VXK_CHUNK_ORDER, ilog2(left));
		struct vxk_chunk *c;
		struct page *page = NULL;
		dma_addr_t h;

		// Keep the chunk aligned in IOVA as in memory, so it can map as a block.
		while (order > 0 && ((r->iova + off) & ((PAGE_SIZE << order) - 1)) != 0) {
			--order;
		}
		for (;; --order) {
			gfp_t gfp = GFP_KERNEL_ACCOUNT | __GFP_ZERO | __GFP_NOWARN;

			if (order > 0) {
				gfp |= __GFP_NORETRY;
			}
			page = alloc_pages(gfp, order);
			if (page != NULL || order == 0) {
				break;
			}
		}
		if (page == NULL) {
			ret = -ENOMEM;
			goto fail;
		}
		split_page(page, order);

		c = kmalloc(sizeof(*c), GFP_KERNEL);
		if (c == NULL) {
			unsigned long i;

			for (i = 0; i < (1ul << order); ++i) {
				__free_page(page + i);
			}
			ret = -ENOMEM;
			goto fail;
		}
		c->page  = page;
		c->order = order;
		list_add_tail(&c->node, &r->chunks);

		h = dma_map_page(vdev->dev, page, 0, PAGE_SIZE << order, DMA_TO_DEVICE);
		if (dma_mapping_error(vdev->dev, h)) {
			ret = -ENOMEM;
			goto fail;
		}
		dma_unmap_page_attrs(vdev->dev, h, PAGE_SIZE << order, DMA_TO_DEVICE,
				     DMA_ATTR_SKIP_CPU_SYNC);

		ret = iommu_map(vdev->domain, r->iova + off, page_to_phys(page),
				PAGE_SIZE << order, prot, GFP_KERNEL);
		if (ret) {
			goto fail;
		}
		off += PAGE_SIZE << order;
	}
	return 0;

fail:
	if (off != 0) {
		iommu_unmap(vdev->domain, r->iova, off);
	}
	vxk_free_chunks(vdev, &r->chunks, false);
	return ret;
}

static void vxk_release_range(struct vxk_dev *vdev, struct vxk_range *r, bool from_device)
{
	iommu_unmap(vdev->domain, r->iova, r->size);
	vxk_free_chunks(vdev, &r->chunks, from_device);
	list_del(&r->node);
	kfree(r);
}

static struct vxk_range *vxk_find(struct list_head *list, u64 iova)
{
	struct vxk_range *r;

	list_for_each_entry(r, list, node) {
		if (r->iova == iova) {
			return r;
		}
	}
	return NULL;
}

///////////////////////////////////////////////////////////////////////////////

static long vxk_ioctl_map(struct vxk_file *f, void __user *arg)
{
	struct vxk_dev *vdev = f->vdev;
	struct vxk_map req;
	struct vxk_range *r, *it;
	int ret;

	if (copy_from_user(&req, arg, sizeof(req))) {
		return -EFAULT;
	}
	if (req.size == 0 || !PAGE_ALIGNED(req.dev_addr) || !PAGE_ALIGNED(req.size)
	 || req.dev_addr >= VXK_DEV_IOVA_END || req.size > VXK_DEV_IOVA_END - req.dev_addr) {
		return -EINVAL;
	}

	mutex_lock(&f->lock);
	list_for_each_entry(it, &f->ranges, node) {
		if (req.dev_addr < it->iova + it->size && it->iova < req.dev_addr + req.size) {
			mutex_unlock(&f->lock);
			return -EEXIST;
		}
	}
	r = kzalloc(sizeof(*r), GFP_KERNEL);
	if (r == NULL) {
		mutex_unlock(&f->lock);
		return -ENOMEM;
	}
	r->iova = req.dev_addr;
	r->size = req.size;
	INIT_LIST_HEAD(&r->chunks);
	ret = vxk_back_range(vdev, r);
	if (ret) {
		kfree(r);
	} else {
		list_add_tail(&r->node, &f->ranges);
	}
	mutex_unlock(&f->lock);
	return ret;
}

static long vxk_ioctl_unmap(struct vxk_file *f, void __user *arg)
{
	struct vxk_range *r;
	u64 dev_addr;

	if (copy_from_user(&dev_addr, arg, sizeof(dev_addr))) {
		return -EFAULT;
	}
	mutex_lock(&f->lock);
	r = vxk_find(&f->ranges, dev_addr);
	if (r != NULL) {
		vxk_release_range(f->vdev, r, true);
	}
	mutex_unlock(&f->lock);
	return r ? 0 : -ENOENT;
}

static long vxk_ioctl_host_alloc(struct vxk_file *f, void __user *arg)
{
	struct vxk_dev *vdev = f->vdev;
	struct vxk_host_alloc req;
	struct vxk_range *r;
	unsigned long iova;
	int ret;

	if (copy_from_user(&req, arg, sizeof(req))) {
		return -EFAULT;
	}
	if (req.size == 0 || req.size > VXK_HOST_IOVA_SIZE) {
		return -EINVAL;
	}
	req.size = PAGE_ALIGN(req.size);

	r = kzalloc(sizeof(*r), GFP_KERNEL);
	if (r == NULL) {
		return -ENOMEM;
	}
	iova = gen_pool_alloc(vdev->host_iova, req.size);
	if (iova == 0) {
		kfree(r);
		return -ENOMEM;
	}
	r->iova = iova;
	r->size = req.size;
	INIT_LIST_HEAD(&r->chunks);
	ret = vxk_back_range(vdev, r);
	if (ret) {
		gen_pool_free(vdev->host_iova, iova, req.size);
		kfree(r);
		return ret;
	}

	req.cp_addr     = r->iova;
	req.mmap_offset = r->iova;
	if (copy_to_user(arg, &req, sizeof(req))) {
		iommu_unmap(vdev->domain, r->iova, r->size);
		vxk_free_chunks(vdev, &r->chunks, false);
		gen_pool_free(vdev->host_iova, iova, req.size);
		kfree(r);
		return -EFAULT;
	}
	mutex_lock(&f->lock);
	list_add_tail(&r->node, &f->host_bufs);
	mutex_unlock(&f->lock);
	return 0;
}

static void vxk_release_host_buf(struct vxk_dev *vdev, struct vxk_range *r)
{
	u64 iova = r->iova;
	u64 size = r->size;

	// User mappings hold their own page references, so pages still mapped
	// into the process stay valid until it unmaps them. The CP writes host
	// memory (completions, DMA downloads) without snooping, so the pages are
	// invalidated like device memory.
	vxk_release_range(vdev, r, true);
	gen_pool_free(vdev->host_iova, iova, size);
}

static long vxk_ioctl_host_free(struct vxk_file *f, void __user *arg)
{
	struct vxk_range *r;
	u64 cp_addr;

	if (copy_from_user(&cp_addr, arg, sizeof(cp_addr))) {
		return -EFAULT;
	}
	mutex_lock(&f->lock);
	r = vxk_find(&f->host_bufs, cp_addr);
	if (r != NULL) {
		vxk_release_host_buf(f->vdev, r);
	}
	mutex_unlock(&f->lock);
	return r ? 0 : -ENOENT;
}

static long vxk_ioctl_wait_irq(struct vxk_file *f, void __user *arg)
{
	struct vxk_dev *vdev = f->vdev;
	struct vxk_wait_irq req;
	long left;

	if (copy_from_user(&req, arg, sizeof(req))) {
		return -EFAULT;
	}
	if (req.timeout_ns != 0) {
		left = wait_event_interruptible_timeout(vdev->irq_wait,
			(u64)atomic64_read(&vdev->irq_count) > req.seen,
			nsecs_to_jiffies(req.timeout_ns));
		if (left < 0) {
			return left;
		}
	}
	req.count = atomic64_read(&vdev->irq_count);
	if (copy_to_user(arg, &req, sizeof(req))) {
		return -EFAULT;
	}
	return 0;
}

static long vxk_ioctl(struct file *file, unsigned int cmd, unsigned long arg)
{
	struct vxk_file *f = file->private_data;
	void __user *uarg = (void __user *)arg;

	switch (cmd) {
	case VXK_IOC_INFO: {
		struct vxk_info info = {
			.version   = VXK_UAPI_VERSION,
			.flags     = VXK_INFO_IOMMU | VXK_INFO_DEV_MMAP,
			.regs_size = f->vdev->regs_size,
			.clock_hz  = f->vdev->clock_hz,
		};
		return copy_to_user(uarg, &info, sizeof(info)) ? -EFAULT : 0;
	}
	case VXK_IOC_MAP:
		return vxk_ioctl_map(f, uarg);
	case VXK_IOC_UNMAP:
		return vxk_ioctl_unmap(f, uarg);
	case VXK_IOC_HOST_ALLOC:
		return vxk_ioctl_host_alloc(f, uarg);
	case VXK_IOC_HOST_FREE:
		return vxk_ioctl_host_free(f, uarg);
	case VXK_IOC_WAIT_IRQ:
		return vxk_ioctl_wait_irq(f, uarg);
	default:
		return -ENOTTY;
	}
}

// Maps the range of `list` that starts at `iova` (a device range or a
// host-memory buffer) into the process.
static int vxk_mmap_range(struct vxk_file *f, struct vm_area_struct *vma,
			  struct list_head *list, u64 iova)
{
	unsigned long npages = vma_pages(vma);
	struct vxk_range *r;
	struct vxk_chunk *c;
	struct page **pages;
	unsigned long n = 0;
	int ret;

	mutex_lock(&f->lock);
	r = vxk_find(list, iova);
	if (r == NULL || ((u64)npages << PAGE_SHIFT) > r->size) {
		mutex_unlock(&f->lock);
		return -EINVAL;
	}
	pages = kvmalloc_array(npages, sizeof(*pages), GFP_KERNEL);
	if (pages == NULL) {
		mutex_unlock(&f->lock);
		return -ENOMEM;
	}
	list_for_each_entry(c, &r->chunks, node) {
		unsigned long i;

		for (i = 0; i < (1ul << c->order) && n < npages; ++i) {
			pages[n++] = c->page + i;
		}
	}
	// Normal non-cacheable, like the device's view of these pages: the AFU
	// does not snoop, so a cached CPU view would go stale both ways.
	vma->vm_page_prot = pgprot_writecombine(vma->vm_page_prot);
	vm_flags_set(vma, VM_DONTEXPAND | VM_DONTDUMP);
	ret = vm_insert_pages(vma, vma->vm_start, pages, &n);
	mutex_unlock(&f->lock);
	kvfree(pages);
	return ret;
}

static int vxk_mmap(struct file *file, struct vm_area_struct *vma)
{
	struct vxk_file *f = file->private_data;
	struct vxk_dev *vdev = f->vdev;
	u64 offset = (u64)vma->vm_pgoff << PAGE_SHIFT;
	unsigned long size = vma->vm_end - vma->vm_start;

	if (offset == VXK_MMAP_REGS) {
		if (size > PAGE_ALIGN(vdev->regs_size)) {
			return -EINVAL;
		}
		vma->vm_page_prot = pgprot_noncached(vma->vm_page_prot);
		vm_flags_set(vma, VM_IO | VM_DONTEXPAND | VM_DONTDUMP);
		return io_remap_pfn_range(vma, vma->vm_start, vdev->regs_phys >> PAGE_SHIFT,
					  size, vma->vm_page_prot);
	}
	if (offset >= VXK_MMAP_DEV) {
		return vxk_mmap_range(f, vma, &f->ranges, offset - VXK_MMAP_DEV);
	}
	return vxk_mmap_range(f, vma, &f->host_bufs, offset);
}

static int vxk_open(struct inode *inode, struct file *file)
{
	struct vxk_dev *vdev = container_of(file->private_data, struct vxk_dev, misc);
	struct vxk_file *f;

	// One process owns the device: its ranges are the domain's only mappings.
	if (atomic_cmpxchg(&vdev->opened, 0, 1) != 0) {
		return -EBUSY;
	}
	f = kzalloc(sizeof(*f), GFP_KERNEL);
	if (f == NULL) {
		atomic_set(&vdev->opened, 0);
		return -ENOMEM;
	}
	f->vdev = vdev;
	mutex_init(&f->lock);
	INIT_LIST_HEAD(&f->ranges);
	INIT_LIST_HEAD(&f->host_bufs);
	file->private_data = f;
	return 0;
}

static int vxk_release(struct inode *inode, struct file *file)
{
	struct vxk_file *f = file->private_data;
	struct vxk_dev *vdev = f->vdev;
	struct vxk_range *r, *tmp;

	// The AFU may still be running work of this process: unmapping first
	// turns its further accesses into SMMU faults rather than writes to
	// memory that has been handed back.
	mutex_lock(&f->lock);
	list_for_each_entry_safe(r, tmp, &f->ranges, node) {
		vxk_release_range(vdev, r, true);
	}
	list_for_each_entry_safe(r, tmp, &f->host_bufs, node) {
		vxk_release_host_buf(vdev, r);
	}
	mutex_unlock(&f->lock);
	mutex_destroy(&f->lock);
	kfree(f);
	atomic_set(&vdev->opened, 0);
	return 0;
}

static const struct file_operations vxk_fops = {
	.owner          = THIS_MODULE,
	.open           = vxk_open,
	.release        = vxk_release,
	.unlocked_ioctl = vxk_ioctl,
	.compat_ioctl   = compat_ptr_ioctl,
	.mmap           = vxk_mmap,
};

///////////////////////////////////////////////////////////////////////////////

static irqreturn_t vxk_irq(int irq, void *data)
{
	struct vxk_dev *vdev = data;

	atomic64_inc(&vdev->irq_count);
	wake_up_interruptible_all(&vdev->irq_wait);
	return IRQ_HANDLED;
}

// Programs the static QoS of the PS ports listed in "vortex,afi-qos"
// (<AFIFM base, read QoS, write QoS> triples). The PS configuration of the
// boot firmware does not cover ports the PL overlay starts using, so the
// driver applies the overlay's values, e.g. a high read QoS for scanout.
static int vxk_set_afi_qos(struct device *dev)
{
	int n = of_property_count_u32_elems(dev->of_node, "vortex,afi-qos");
	int i;

	if (n == -EINVAL) {
		return 0;
	}
	if (n <= 0 || (n % 3) != 0) {
		dev_err(dev, "vortex,afi-qos must hold <base rdqos wrqos> triples\n");
		return -EINVAL;
	}
	for (i = 0; i < n; i += 3) {
		u32 base, rd, wr;
		void __iomem *regs;
		bool known = false;
		unsigned int k;

		of_property_read_u32_index(dev->of_node, "vortex,afi-qos", i, &base);
		of_property_read_u32_index(dev->of_node, "vortex,afi-qos", i + 1, &rd);
		of_property_read_u32_index(dev->of_node, "vortex,afi-qos", i + 2, &wr);
		for (k = 0; k < ARRAY_SIZE(vxk_afifm_bases); ++k) {
			known |= (base == vxk_afifm_bases[k]);
		}
		if (!known || rd > VXK_AFIFM_QOS_MAX || wr > VXK_AFIFM_QOS_MAX) {
			dev_err(dev, "vortex,afi-qos: <0x%x %u %u> is not an AFIFM base with "
				"4-bit QoS values\n", base, rd, wr);
			return -EINVAL;
		}
		regs = ioremap(base, VXK_AFIFM_WRQOS + 4);
		if (regs == NULL) {
			return -ENOMEM;
		}
		writel(rd, regs + VXK_AFIFM_RDQOS);
		writel(wr, regs + VXK_AFIFM_WRQOS);
		iounmap(regs);
		dev_info(dev, "AFIFM 0x%x: read QoS %u, write QoS %u\n", base, rd, wr);
	}
	return 0;
}

static void vxk_free_domain(void *data)
{
	struct vxk_dev *vdev = data;

	iommu_detach_device(vdev->domain, vdev->dev);
	iommu_domain_free(vdev->domain);
}

static int vxk_probe(struct platform_device *pdev)
{
	struct device *dev = &pdev->dev;
	struct vxk_dev *vdev;
	struct resource *res;
	int irq, ret;

	if (!device_iommu_mapped(dev)) {
		dev_err(dev, "no IOMMU translates this device: enable the SMMU and give the "
			     "node its stream IDs (iommus); see sw/driver/kria/README.md\n");
		return -ENODEV;
	}

	vdev = devm_kzalloc(dev, sizeof(*vdev), GFP_KERNEL);
	if (vdev == NULL) {
		return -ENOMEM;
	}
	vdev->dev = dev;
	platform_set_drvdata(pdev, vdev);
	atomic_set(&vdev->opened, 0);
	atomic64_set(&vdev->irq_count, 0);
	init_waitqueue_head(&vdev->irq_wait);

	res = platform_get_resource(pdev, IORESOURCE_MEM, 0);
	if (res == NULL) {
		dev_err(dev, "no register window (reg)\n");
		return -EINVAL;
	}
	if (devm_request_mem_region(dev, res->start, resource_size(res), VXK_NAME) == NULL) {
		return -EBUSY;
	}
	vdev->regs_phys = res->start;
	vdev->regs_size = resource_size(res);
	vdev->regs = devm_ioremap(dev, res->start, resource_size(res));
	if (vdev->regs == NULL) {
		return -ENOMEM;
	}

	// The kernel clock the image was built for; the PL clocks are set by the
	// overlay, so the AFU node carries their result. Optional: 0 = unknown.
	if (of_property_read_u32(dev->of_node, "clock-frequency", &vdev->clock_hz)) {
		vdev->clock_hz = 0;
	}

	ret = vxk_set_afi_qos(dev);
	if (ret) {
		return ret;
	}

	// Only used to clean and invalidate caches over device pages.
	ret = dma_set_mask_and_coherent(dev, DMA_BIT_MASK(VXK_DMA_BITS));
	if (ret) {
		return ret;
	}

#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 11, 0)
	vdev->domain = iommu_paging_domain_alloc(dev);
	if (IS_ERR(vdev->domain)) {
		return PTR_ERR(vdev->domain);
	}
#else
	vdev->domain = iommu_domain_alloc(dev->bus);
	if (vdev->domain == NULL) {
		return -ENOMEM;
	}
#endif
	if (vdev->domain->geometry.force_aperture
	 && vdev->domain->geometry.aperture_end < VXK_HOST_IOVA_BASE + VXK_HOST_IOVA_SIZE - 1) {
		dev_err(dev, "the IOMMU aperture ends at 0x%llx, below the host window\n",
			(unsigned long long)vdev->domain->geometry.aperture_end);
		iommu_domain_free(vdev->domain);
		return -EINVAL;
	}
	ret = iommu_attach_device(vdev->domain, dev);
	if (ret) {
		dev_err(dev, "cannot attach the IOMMU domain: %d\n", ret);
		iommu_domain_free(vdev->domain);
		return ret;
	}
	ret = devm_add_action_or_reset(dev, vxk_free_domain, vdev);
	if (ret) {
		return ret;
	}

	vdev->host_iova = devm_gen_pool_create(dev, PAGE_SHIFT, NUMA_NO_NODE, "vortex-kria-host");
	if (IS_ERR(vdev->host_iova)) {
		return PTR_ERR(vdev->host_iova);
	}
	ret = gen_pool_add(vdev->host_iova, VXK_HOST_IOVA_BASE, VXK_HOST_IOVA_SIZE, NUMA_NO_NODE);
	if (ret) {
		return ret;
	}

	// The first interrupt is the command processor's (the second, the
	// display's, belongs to the KMS part).
	irq = platform_get_irq_optional(pdev, 0);
	if (irq > 0) {
		ret = devm_request_irq(dev, irq, vxk_irq, 0, VXK_NAME, vdev);
		if (ret) {
			return ret;
		}
	} else if (irq != -ENXIO) {
		return irq;
	}

	ret = vxk_kms_probe(pdev, vdev->regs, vdev->domain, &vdev->kms);
	if (ret) {
		return ret;
	}

	vdev->id = ida_alloc(&vxk_ida, GFP_KERNEL);
	if (vdev->id < 0) {
		vxk_kms_remove(vdev->kms);
		return vdev->id;
	}
	snprintf(vdev->name, sizeof(vdev->name), VXK_NAME "%d", vdev->id);
	vdev->misc.minor  = MISC_DYNAMIC_MINOR;
	vdev->misc.name   = vdev->name;
	vdev->misc.fops   = &vxk_fops;
	vdev->misc.parent = dev;
	ret = misc_register(&vdev->misc);
	if (ret) {
		ida_free(&vxk_ida, vdev->id);
		vxk_kms_remove(vdev->kms);
		return ret;
	}
	dev_info(dev, "/dev/%s: registers %pa+0x%llx, irq %d, clock %u kHz\n", vdev->name,
		 &vdev->regs_phys, (unsigned long long)vdev->regs_size, irq,
		 vdev->clock_hz / 1000);
	return 0;
}

static void vxk_remove(struct platform_device *pdev)
{
	struct vxk_dev *vdev = platform_get_drvdata(pdev);

	misc_deregister(&vdev->misc);
	ida_free(&vxk_ida, vdev->id);
	vxk_kms_remove(vdev->kms);
}

struct vxk_kms *vxk_kms_from_dev(struct device *dev)
{
	struct vxk_dev *vdev = dev_get_drvdata(dev);

	return vdev ? vdev->kms : NULL;
}

#if LINUX_VERSION_CODE < KERNEL_VERSION(6, 11, 0)
static int vxk_remove_int(struct platform_device *pdev)
{
	vxk_remove(pdev);
	return 0;
}
#endif

static const struct of_device_id vxk_of_match[] = {
	{ .compatible = "vortex,kria-afu" },
	{ }
};
MODULE_DEVICE_TABLE(of, vxk_of_match);

static struct platform_driver vxk_driver = {
	.probe  = vxk_probe,
#if LINUX_VERSION_CODE < KERNEL_VERSION(6, 11, 0)
	.remove = vxk_remove_int,
#else
	.remove = vxk_remove,
#endif
	.driver = {
		.name           = VXK_NAME,
		.of_match_table = vxk_of_match,
	},
};
module_platform_driver(vxk_driver);

MODULE_DESCRIPTION("Vortex GPU AFU on Zynq UltraScale+ (Kria)");
MODULE_LICENSE("GPL");
