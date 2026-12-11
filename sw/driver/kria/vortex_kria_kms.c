// SPDX-License-Identifier: GPL-2.0-only OR Apache-2.0
// Copyright © 2019-2023
//
// The Vortex display engine as the KMS CRTC of the Kria DisplayPort output.
//
// The engine sits in the PL and feeds the PS DisplayPort subsystem's live
// video input. Its registers are reachable two ways: as DCRs through the
// command processor (user space, which owns the command ring) and through
// the AFU's MMIO display window, which this driver uses. The CRTC:
//   - on enable, hands the mode to the DisplayPort subsystem's live-video
//     layer (pixel clock, stream timing; the encoder then trains the link),
//     then programs the same timing into the engine and enables it;
//   - scans out kernel framebuffers: each one is mapped into the device's
//     IOMMU domain in the kernel scanout window and flipped to at vblank;
//   - completes commit events at the vblank that latched the flip, from the
//     engine's display interrupt.
//
// The Xilinx DisplayPort driver of this kernel takes an external CRTC through
// the xlnx DRM pipeline: the CRTC's device creates the DRM device from its
// graph, in which the DisplayPort subsystem is the encoder and connector, and
// drives the subsystem's live layer as an xlnx bridge.

#include <linux/component.h>
#include <linux/genalloc.h>
#include <linux/interrupt.h>
#include <linux/io.h>
#include <linux/iommu.h>
#include <linux/of.h>
#include <linux/platform_device.h>
#include <linux/scatterlist.h>
#include <linux/slab.h>
#include <video/videomode.h>

#include <drm/drm_atomic.h>
#include <drm/drm_atomic_helper.h>
#include <drm/drm_crtc.h>
#include <drm/drm_device.h>
#include <drm/drm_fb_dma_helper.h>
#include <drm/drm_fourcc.h>
#include <drm/drm_framebuffer.h>
#include <drm/drm_gem_dma_helper.h>
#include <drm/drm_modes.h>
#include <drm/drm_modeset_helper_vtables.h>
#include <drm/drm_plane.h>
#include <drm/drm_vblank.h>
#include <uapi/linux/media-bus-format.h>

#include "xlnx_bridge.h"
#include "xlnx_crtc.h"
#include "xlnx_drv.h"

#include "vortex_kria_kms.h"

// Display registers: the engine's DCRs (VX_types.toml [dcr_disp]), reached
// at window + 4 * (dcr - DCR_BASE) of the AFU register file.
#define DISP_WINDOW          0x2000
#define DISP_DCR_BASE        0x300
#define DISP_CTRL            0x300
#define DISP_FB_ADDR0        0x301
#define DISP_FB_ADDR1        0x302
#define DISP_FB_PITCH        0x303
#define DISP_HTIMING0        0x304
#define DISP_HTIMING1        0x305
#define DISP_VTIMING0        0x306
#define DISP_VTIMING1        0x307
#define DISP_VBLANK_ADDR0    0x308
#define DISP_VBLANK_ADDR1    0x309
#define DISP_BORDER          0x30A
#define DISP_IRQ_MASK        0x30B
#define DISP_FLIP_CTRL       0x30C
#define DISP_FRAME_COUNT     0x310
#define DISP_ACTIVE_ADDR0    0x311
#define DISP_ACTIVE_ADDR1    0x312
#define DISP_IRQ_STATUS      0x315

#define DISP_CTRL_ENABLE     (1u << 0)
#define DISP_CTRL_FMT_SHIFT  1
#define DISP_CTRL_FMT_XRGB   0u
#define DISP_CTRL_FMT_RGB565 1u
#define DISP_CTRL_HSYNC_HIGH (1u << 3)
#define DISP_CTRL_VSYNC_HIGH (1u << 4)
#define DISP_IRQ_VBLANK      (1u << 0)
#define DISP_FLIP_IMMEDIATE  (1u << 0)

// IOMMU window of kernel framebuffers, above the host-memory window.
#define VXK_KMS_IOVA_BASE    0x140000000ull
#define VXK_KMS_IOVA_SIZE    0x40000000ull

// The engine's timing registers hold 16-bit counts.
#define VXK_KMS_MAX_DIM      4096
#define VXK_KMS_MAX_TOTAL    0xffff
// Scanout base and line pitch alignment the engine requires, in bytes.
#define VXK_KMS_SCANOUT_ALIGN 64

struct vxk_kms {
	struct device          *dev;
	void __iomem           *regs;
	struct iommu_domain    *domain;
	struct gen_pool        *iova;
	struct platform_device *master;
	struct xlnx_bridge     *live;
	int                     irq;
	struct xlnx_crtc        xcrtc;
	struct drm_plane        plane;
	bool                    live_on;
	// The commit event waiting for its flip to latch, and the scanout base
	// that flip programmed (0: complete at the next vblank). event_lock.
	struct drm_pending_vblank_event *event;
	u64                     event_addr;
};

// A plane state carries the IOVA its framebuffer is mapped at while the
// state is current.
struct vxk_plane_state {
	struct drm_plane_state base;
	u64                    iova;
	u64                    iova_size;
};

static const u32 vxk_kms_formats[] = { DRM_FORMAT_XRGB8888, DRM_FORMAT_RGB565 };

static struct vxk_kms *crtc_to_kms(struct drm_crtc *crtc)
{
	return container_of(to_xlnx_crtc(crtc), struct vxk_kms, xcrtc);
}

static struct vxk_kms *plane_to_kms(struct drm_plane *plane)
{
	return container_of(plane, struct vxk_kms, plane);
}

static struct vxk_plane_state *to_vxk_state(struct drm_plane_state *s)
{
	return container_of(s, struct vxk_plane_state, base);
}

static void disp_write(struct vxk_kms *kms, u32 dcr, u32 value)
{
	writel(value, kms->regs + DISP_WINDOW + 4 * (dcr - DISP_DCR_BASE));
}

static u32 disp_read(struct vxk_kms *kms, u32 dcr)
{
	return readl(kms->regs + DISP_WINDOW + 4 * (dcr - DISP_DCR_BASE));
}

static u64 disp_active_addr(struct vxk_kms *kms)
{
	u32 lo = disp_read(kms, DISP_ACTIVE_ADDR0);
	u32 hi = disp_read(kms, DISP_ACTIVE_ADDR1);

	return ((u64)hi << 32) | lo;
}

///////////////////////////////////////////////////////////////////////////////
// Primary plane

static struct drm_plane_state *vxk_plane_duplicate_state(struct drm_plane *plane)
{
	struct vxk_plane_state *s = kzalloc(sizeof(*s), GFP_KERNEL);

	if (s == NULL) {
		return NULL;
	}
	__drm_atomic_helper_plane_duplicate_state(plane, &s->base);
	return &s->base;
}

static void vxk_plane_destroy_state(struct drm_plane *plane, struct drm_plane_state *state)
{
	__drm_atomic_helper_plane_destroy_state(state);
	kfree(to_vxk_state(state));
}

static void vxk_plane_reset(struct drm_plane *plane)
{
	struct vxk_plane_state *s;

	if (plane->state != NULL) {
		vxk_plane_destroy_state(plane, plane->state);
		plane->state = NULL;
	}
	s = kzalloc(sizeof(*s), GFP_KERNEL);
	if (s != NULL) {
		__drm_atomic_helper_plane_reset(plane, &s->base);
	}
}

static u32 vxk_fb_offset(const struct drm_plane_state *ps)
{
	const struct drm_framebuffer *fb = ps->fb;

	return fb->offsets[0] + (ps->src_y >> 16) * fb->pitches[0]
	     + (ps->src_x >> 16) * fb->format->cpp[0];
}

static int vxk_plane_atomic_check(struct drm_plane *plane, struct drm_atomic_state *state)
{
	struct drm_plane_state *ps = drm_atomic_get_new_plane_state(state, plane);
	struct drm_plane_state *old = drm_atomic_get_old_plane_state(state, plane);
	struct drm_crtc_state *cs;
	int ret;

	if (ps->crtc == NULL || ps->fb == NULL) {
		return 0;
	}
	cs = drm_atomic_get_new_crtc_state(state, ps->crtc);
	// The pixel format is part of the engine's mode.
	if (old->fb != NULL && old->fb->format->format != ps->fb->format->format) {
		cs->mode_changed = true;
	}
	// An immediate flip takes the new address mid-frame but keeps the pitch
	// and format until the next vblank, so an async flip may change neither.
	if (cs->async_flip && (old->fb == NULL || cs->mode_changed
			       || old->fb->pitches[0] != ps->fb->pitches[0])) {
		return -EINVAL;
	}
	ret = drm_atomic_helper_check_plane_state(ps, cs, DRM_PLANE_NO_SCALING,
						  DRM_PLANE_NO_SCALING, false, true);
	if (ret) {
		return ret;
	}
	// The engine fetches whole 64-byte words from an aligned base.
	if (!IS_ALIGNED(ps->fb->pitches[0], VXK_KMS_SCANOUT_ALIGN)
	 || !IS_ALIGNED(vxk_fb_offset(ps), VXK_KMS_SCANOUT_ALIGN)) {
		return -EINVAL;
	}
	return 0;
}

// Maps the framebuffer's memory into the device's IOMMU domain, read-only,
// in the kernel scanout window.
static int vxk_plane_prepare_fb(struct drm_plane *plane, struct drm_plane_state *ps)
{
	struct vxk_kms *kms = plane_to_kms(plane);
	struct vxk_plane_state *s = to_vxk_state(ps);
	struct drm_gem_dma_object *obj;
	struct sg_table *sgt;
	unsigned long iova;
	size_t size;
	ssize_t mapped;

	if (ps->fb == NULL) {
		return 0;
	}
	obj = drm_fb_dma_get_gem_obj(ps->fb, 0);
	size = PAGE_ALIGN(obj->base.size);
	sgt = obj->sgt ? obj->sgt : drm_gem_dma_get_sg_table(obj);
	if (IS_ERR(sgt)) {
		return PTR_ERR(sgt);
	}
	iova = gen_pool_alloc(kms->iova, size);
	if (iova == 0) {
		mapped = -ENOMEM;
		goto out;
	}
	mapped = iommu_map_sgtable(kms->domain, iova, sgt, IOMMU_READ);
	if (mapped < (ssize_t)obj->base.size) {
		if (mapped > 0) {
			iommu_unmap(kms->domain, iova, mapped);
		}
		gen_pool_free(kms->iova, iova, size);
		mapped = -ENOMEM;
		goto out;
	}
	s->iova = iova;
	s->iova_size = size;
	mapped = 0;
out:
	if (sgt != obj->sgt) {
		sg_free_table(sgt);
		kfree(sgt);
	}
	return mapped;
}

// Called once the commit that replaced this state is done, so the engine
// already scans out of the new framebuffer.
static void vxk_plane_cleanup_fb(struct drm_plane *plane, struct drm_plane_state *ps)
{
	struct vxk_kms *kms = plane_to_kms(plane);
	struct vxk_plane_state *s = to_vxk_state(ps);

	if (s->iova_size == 0) {
		return;
	}
	iommu_unmap(kms->domain, s->iova, s->iova_size);
	gen_pool_free(kms->iova, s->iova, s->iova_size);
	s->iova = 0;
	s->iova_size = 0;
}

static void vxk_plane_atomic_update(struct drm_plane *plane, struct drm_atomic_state *state)
{
	struct vxk_kms *kms = plane_to_kms(plane);
	struct drm_plane_state *ps = drm_atomic_get_new_plane_state(state, plane);
	struct vxk_plane_state *s = to_vxk_state(ps);
	struct drm_crtc_state *cs;
	u64 addr;

	if (ps->fb == NULL || s->iova_size == 0) {
		return;
	}
	addr = s->iova + vxk_fb_offset(ps);
	cs = drm_atomic_get_new_crtc_state(state, ps->crtc);
	// An async flip is taken at the next line the engine fetches; any other
	// at vblank, with the pitch. Writing FB_ADDR0 arms it.
	disp_write(kms, DISP_FLIP_CTRL, (cs != NULL && cs->async_flip) ? DISP_FLIP_IMMEDIATE : 0);
	disp_write(kms, DISP_FB_PITCH, ps->fb->pitches[0]);
	disp_write(kms, DISP_FB_ADDR1, upper_32_bits(addr));
	disp_write(kms, DISP_FB_ADDR0, lower_32_bits(addr));
	kms->event_addr = addr;
}

static void vxk_plane_atomic_disable(struct drm_plane *plane, struct drm_atomic_state *state)
{
	// The engine has no plane enable: it keeps the last frame until the
	// CRTC turns it off or another flip replaces it.
}

static const struct drm_plane_helper_funcs vxk_kms_plane_helper_funcs = {
	.prepare_fb     = vxk_plane_prepare_fb,
	.cleanup_fb     = vxk_plane_cleanup_fb,
	.atomic_check   = vxk_plane_atomic_check,
	.atomic_update  = vxk_plane_atomic_update,
	.atomic_disable = vxk_plane_atomic_disable,
};

static const struct drm_plane_funcs vxk_kms_plane_funcs = {
	.update_plane           = drm_atomic_helper_update_plane,
	.disable_plane          = drm_atomic_helper_disable_plane,
	.destroy                = drm_plane_cleanup,
	.reset                  = vxk_plane_reset,
	.atomic_duplicate_state = vxk_plane_duplicate_state,
	.atomic_destroy_state   = vxk_plane_destroy_state,
};

///////////////////////////////////////////////////////////////////////////////
// CRTC

static enum drm_mode_status vxk_kms_crtc_mode_valid(struct drm_crtc *crtc,
						    const struct drm_display_mode *mode)
{
	if (mode->flags & (DRM_MODE_FLAG_INTERLACE | DRM_MODE_FLAG_DBLSCAN)) {
		return MODE_NO_INTERLACE;
	}
	if (mode->hdisplay > VXK_KMS_MAX_DIM || mode->vdisplay > VXK_KMS_MAX_DIM) {
		return MODE_BAD_HVALUE;
	}
	if (mode->htotal > VXK_KMS_MAX_TOTAL || mode->vtotal > VXK_KMS_MAX_TOTAL) {
		return MODE_BAD_VVALUE;
	}
	// The engine's vblank event is the first line after the active area.
	if (mode->vdisplay >= mode->vtotal) {
		return MODE_V_ILLEGAL;
	}
	return MODE_OK;
}

static u32 vxk_ctrl_format(const struct drm_crtc *crtc)
{
	const struct drm_plane_state *ps = crtc->primary->state;

	if (ps != NULL && ps->fb != NULL && ps->fb->format->format == DRM_FORMAT_RGB565) {
		return DISP_CTRL_FMT_RGB565;
	}
	return DISP_CTRL_FMT_XRGB;
}

static void vxk_kms_crtc_atomic_enable(struct drm_crtc *crtc, struct drm_atomic_state *state)
{
	struct vxk_kms *kms = crtc_to_kms(crtc);
	struct drm_display_mode *mode = &crtc->state->adjusted_mode;
	struct videomode vm;
	u32 ctrl;
	int ret;

	// The live layer first: it sets the pixel clock the engine's video side
	// runs on.
	drm_display_mode_to_videomode(mode, &vm);
	ret = xlnx_bridge_set_input(kms->live, mode->hdisplay, mode->vdisplay,
				    MEDIA_BUS_FMT_RBG888_1X24);
	if (ret == 0) {
		ret = xlnx_bridge_set_timing(kms->live, &vm);
	}
	if (ret == 0) {
		ret = xlnx_bridge_enable(kms->live);
	}
	if (ret) {
		dev_err(kms->dev, "cannot enable the DisplayPort live input at %dx%d@%d: %d\n",
			mode->hdisplay, mode->vdisplay, drm_mode_vrefresh(mode), ret);
		return;
	}
	kms->live_on = true;

	// Timing is sampled when the engine is enabled, so it is written with
	// the engine off; the engine starts in vblank showing the border.
	disp_write(kms, DISP_CTRL, 0);
	disp_write(kms, DISP_HTIMING0, (u32)mode->htotal << 16 | mode->hdisplay);
	disp_write(kms, DISP_HTIMING1, (u32)mode->hsync_end << 16 | mode->hsync_start);
	disp_write(kms, DISP_VTIMING0, (u32)mode->vtotal << 16 | mode->vdisplay);
	disp_write(kms, DISP_VTIMING1, (u32)mode->vsync_end << 16 | mode->vsync_start);
	disp_write(kms, DISP_VBLANK_ADDR0, 0);
	disp_write(kms, DISP_VBLANK_ADDR1, 0);
	disp_write(kms, DISP_BORDER, 0);
	disp_write(kms, DISP_FLIP_CTRL, 0);
	ctrl = DISP_CTRL_ENABLE | vxk_ctrl_format(crtc) << DISP_CTRL_FMT_SHIFT;
	if (mode->flags & DRM_MODE_FLAG_PHSYNC) {
		ctrl |= DISP_CTRL_HSYNC_HIGH;
	}
	if (mode->flags & DRM_MODE_FLAG_PVSYNC) {
		ctrl |= DISP_CTRL_VSYNC_HIGH;
	}
	disp_write(kms, DISP_CTRL, ctrl);
	drm_crtc_vblank_on(crtc);
	dev_info(kms->dev, "display at " DRM_MODE_FMT "\n", DRM_MODE_ARG(mode));
}

static void vxk_kms_crtc_atomic_disable(struct drm_crtc *crtc, struct drm_atomic_state *state)
{
	struct vxk_kms *kms = crtc_to_kms(crtc);
	struct drm_pending_vblank_event *event;

	drm_crtc_vblank_off(crtc);
	disp_write(kms, DISP_CTRL, 0);
	if (kms->live_on) {
		xlnx_bridge_disable(kms->live);
		kms->live_on = false;
	}

	// Nothing will latch any more: complete what is pending now.
	spin_lock_irq(&crtc->dev->event_lock);
	event = kms->event;
	kms->event = NULL;
	if (event != NULL) {
		drm_crtc_send_vblank_event(crtc, event);
		drm_crtc_vblank_put(crtc);
	}
	if (crtc->state->event != NULL) {
		drm_crtc_send_vblank_event(crtc, crtc->state->event);
		crtc->state->event = NULL;
	}
	spin_unlock_irq(&crtc->dev->event_lock);
}

static void vxk_kms_crtc_atomic_flush(struct drm_crtc *crtc, struct drm_atomic_state *state)
{
	struct vxk_kms *kms = crtc_to_kms(crtc);
	struct drm_pending_vblank_event *event = crtc->state->event;
	struct drm_crtc_state *cs = drm_atomic_get_new_crtc_state(state, crtc);
	struct drm_plane_state *ps = drm_atomic_get_new_plane_state(state, crtc->primary);

	if (event == NULL) {
		return;
	}
	crtc->state->event = NULL;
	// A commit that flipped nothing completes at the next vblank.
	if (ps == NULL || ps->fb == NULL) {
		kms->event_addr = 0;
	}
	spin_lock_irq(&crtc->dev->event_lock);
	if (cs->active && drm_crtc_vblank_get(crtc) == 0) {
		WARN_ON(kms->event != NULL);
		kms->event = event;
	} else {
		drm_crtc_send_vblank_event(crtc, event);
	}
	spin_unlock_irq(&crtc->dev->event_lock);
}

static int vxk_kms_crtc_atomic_check(struct drm_crtc *crtc, struct drm_atomic_state *state)
{
	return drm_atomic_add_affected_planes(state, crtc);
}

static int vxk_kms_enable_vblank(struct drm_crtc *crtc)
{
	struct vxk_kms *kms = crtc_to_kms(crtc);

	disp_write(kms, DISP_IRQ_STATUS, DISP_IRQ_VBLANK);
	disp_write(kms, DISP_IRQ_MASK, DISP_IRQ_VBLANK);
	return 0;
}

static void vxk_kms_disable_vblank(struct drm_crtc *crtc)
{
	struct vxk_kms *kms = crtc_to_kms(crtc);

	disp_write(kms, DISP_IRQ_MASK, 0);
}

static const struct drm_crtc_helper_funcs vxk_kms_crtc_helper_funcs = {
	.mode_valid     = vxk_kms_crtc_mode_valid,
	.atomic_check   = vxk_kms_crtc_atomic_check,
	.atomic_flush   = vxk_kms_crtc_atomic_flush,
	.atomic_enable  = vxk_kms_crtc_atomic_enable,
	.atomic_disable = vxk_kms_crtc_atomic_disable,
};

static const struct drm_crtc_funcs vxk_kms_crtc_funcs = {
	.destroy                = drm_crtc_cleanup,
	.set_config             = drm_atomic_helper_set_config,
	.page_flip              = drm_atomic_helper_page_flip,
	.reset                  = drm_atomic_helper_crtc_reset,
	.atomic_duplicate_state = drm_atomic_helper_crtc_duplicate_state,
	.atomic_destroy_state   = drm_atomic_helper_crtc_destroy_state,
	.enable_vblank          = vxk_kms_enable_vblank,
	.disable_vblank         = vxk_kms_disable_vblank,
};

// Display interrupt: a vblank event happened. The pending commit event
// completes once the engine scans out what that commit flipped to.
static irqreturn_t vxk_kms_irq(int irq, void *data)
{
	struct vxk_kms *kms = data;
	struct drm_crtc *crtc = &kms->xcrtc.crtc;
	struct drm_pending_vblank_event *event = NULL;
	unsigned long flags;

	if ((disp_read(kms, DISP_IRQ_STATUS) & DISP_IRQ_VBLANK) == 0) {
		return IRQ_NONE;
	}
	disp_write(kms, DISP_IRQ_STATUS, DISP_IRQ_VBLANK);
	drm_crtc_handle_vblank(crtc);

	spin_lock_irqsave(&crtc->dev->event_lock, flags);
	if (kms->event != NULL
	 && (kms->event_addr == 0 || disp_active_addr(kms) == kms->event_addr)) {
		event = kms->event;
		kms->event = NULL;
		drm_crtc_send_vblank_event(crtc, event);
	}
	spin_unlock_irqrestore(&crtc->dev->event_lock, flags);
	if (event != NULL) {
		drm_crtc_vblank_put(crtc);
	}
	return IRQ_HANDLED;
}

///////////////////////////////////////////////////////////////////////////////
// xlnx DRM pipeline component

static u32 vxk_kms_get_format(struct xlnx_crtc *xcrtc)
{
	return DRM_FORMAT_XRGB8888;
}

static unsigned int vxk_kms_get_align(struct xlnx_crtc *xcrtc)
{
	return VXK_KMS_SCANOUT_ALIGN;
}

static int vxk_kms_get_max_dim(struct xlnx_crtc *xcrtc)
{
	return VXK_KMS_MAX_DIM;
}

static int vxk_kms_bind(struct device *dev, struct device *master, void *data)
{
	struct vxk_kms *kms = vxk_kms_from_dev(dev);
	struct drm_device *drm = data;
	struct device_node *port;
	int ret;

	if (kms == NULL) {
		return -ENODEV;
	}
	ret = drm_universal_plane_init(drm, &kms->plane, 0, &vxk_kms_plane_funcs,
				       vxk_kms_formats, ARRAY_SIZE(vxk_kms_formats), NULL,
				       DRM_PLANE_TYPE_PRIMARY, NULL);
	if (ret) {
		return ret;
	}
	drm_plane_helper_add(&kms->plane, &vxk_kms_plane_helper_funcs);

	ret = drm_crtc_init_with_planes(drm, &kms->xcrtc.crtc, &kms->plane, NULL,
					&vxk_kms_crtc_funcs, NULL);
	if (ret) {
		drm_plane_cleanup(&kms->plane);
		return ret;
	}
	drm_crtc_helper_add(&kms->xcrtc.crtc, &vxk_kms_crtc_helper_funcs);
	// Async page flips map onto the engine's immediate flips.
	drm->mode_config.async_page_flip = true;

	// The DisplayPort encoder finds its CRTC through this port of the graph;
	// the reference is dropped at unbind.
	port = of_get_child_by_name(dev->of_node, "port");
	kms->xcrtc.crtc.port = port;

	kms->xcrtc.get_format     = vxk_kms_get_format;
	kms->xcrtc.get_align      = vxk_kms_get_align;
	kms->xcrtc.get_max_width  = vxk_kms_get_max_dim;
	kms->xcrtc.get_max_height = vxk_kms_get_max_dim;
	xlnx_crtc_register(drm, &kms->xcrtc);
	return 0;
}

static void vxk_kms_unbind(struct device *dev, struct device *master, void *data)
{
	struct vxk_kms *kms = vxk_kms_from_dev(dev);
	struct drm_device *drm = data;

	xlnx_crtc_unregister(drm, &kms->xcrtc);
	of_node_put(kms->xcrtc.crtc.port);
	drm_crtc_cleanup(&kms->xcrtc.crtc);
	drm_plane_cleanup(&kms->plane);
}

static const struct component_ops vxk_kms_component_ops = {
	.bind   = vxk_kms_bind,
	.unbind = vxk_kms_unbind,
};

int vxk_kms_probe(struct platform_device *pdev, void __iomem *regs,
		  struct iommu_domain *domain, struct vxk_kms **out)
{
	struct device *dev = &pdev->dev;
	struct device_node *dp_node;
	struct vxk_kms *kms;
	int irq, ret;

	*out = NULL;
	dp_node = of_parse_phandle(dev->of_node, "xlnx,disp-bridge", 0);
	if (dp_node == NULL) {
		return 0;
	}

	kms = devm_kzalloc(dev, sizeof(*kms), GFP_KERNEL);
	if (kms == NULL) {
		of_node_put(dp_node);
		return -ENOMEM;
	}
	kms->dev    = dev;
	kms->regs   = regs;
	kms->domain = domain;

	kms->iova = devm_gen_pool_create(dev, PAGE_SHIFT, NUMA_NO_NODE, "vortex-kria-scanout");
	if (IS_ERR(kms->iova)) {
		of_node_put(dp_node);
		return PTR_ERR(kms->iova);
	}
	ret = gen_pool_add(kms->iova, VXK_KMS_IOVA_BASE, VXK_KMS_IOVA_SIZE, NUMA_NO_NODE);
	if (ret) {
		of_node_put(dp_node);
		return ret;
	}

	// The display interrupt is the second one; vblank events need it.
	irq = platform_get_irq(pdev, 1);
	if (irq < 0) {
		of_node_put(dp_node);
		dev_err(dev, "the display needs its interrupt (the node's second)\n");
		return irq;
	}
	kms->irq = irq;
	disp_write(kms, DISP_IRQ_MASK, 0);
	disp_write(kms, DISP_IRQ_STATUS, DISP_IRQ_VBLANK);
	ret = devm_request_irq(dev, irq, vxk_kms_irq, 0, "vortex-kria-display", kms);
	if (ret) {
		of_node_put(dp_node);
		return ret;
	}

	// The DisplayPort subsystem registers its live layers when it probes.
	kms->live = of_xlnx_bridge_get(dp_node);
	of_node_put(dp_node);
	if (kms->live == NULL) {
		return -EPROBE_DEFER;
	}

	// The component binds from within xlnx_drm_pipeline_init(), and finds
	// its state through *out.
	*out = kms;
	ret = component_add(dev, &vxk_kms_component_ops);
	if (ret) {
		goto err_bridge;
	}
	kms->master = xlnx_drm_pipeline_init(pdev);
	if (IS_ERR(kms->master)) {
		ret = PTR_ERR(kms->master);
		dev_err(dev, "cannot create the DRM pipeline: %d\n", ret);
		goto err_component;
	}
	return 0;

err_component:
	component_del(dev, &vxk_kms_component_ops);
err_bridge:
	of_xlnx_bridge_put(kms->live);
	*out = NULL;
	return ret;
}

void vxk_kms_remove(struct vxk_kms *kms)
{
	if (kms == NULL) {
		return;
	}
	disp_write(kms, DISP_IRQ_MASK, 0);
	devm_free_irq(kms->dev, kms->irq, kms);
	xlnx_drm_pipeline_exit(kms->master);
	component_del(kms->dev, &vxk_kms_component_ops);
	of_xlnx_bridge_put(kms->live);
}
