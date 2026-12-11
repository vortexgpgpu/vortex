// SPDX-License-Identifier: GPL-2.0-only OR Apache-2.0
// Copyright © 2019-2023

#ifndef VORTEX_KRIA_KMS_H
#define VORTEX_KRIA_KMS_H

#include <linux/device.h>
#include <linux/iommu.h>
#include <linux/of.h>
#include <linux/platform_device.h>

struct vxk_kms;

// The KMS state of an AFU device, which the driver keeps in its drvdata.
struct vxk_kms *vxk_kms_from_dev(struct device *dev);

#ifdef VXK_KMS

// Creates the DRM device when the AFU node links to the DisplayPort
// subsystem ("xlnx,disp-bridge"); leaves *out NULL otherwise. `regs` maps
// the AFU register file, `domain` is the device's IOMMU domain. *out must be
// reachable through vxk_kms_from_dev() before the call.
int vxk_kms_probe(struct platform_device *pdev, void __iomem *regs,
		  struct iommu_domain *domain, struct vxk_kms **out);
void vxk_kms_remove(struct vxk_kms *kms);

#else

static inline int vxk_kms_probe(struct platform_device *pdev, void __iomem *regs,
				struct iommu_domain *domain, struct vxk_kms **out)
{
	*out = NULL;
	if (of_property_present(pdev->dev.of_node, "xlnx,disp-bridge")) {
		dev_warn(&pdev->dev, "the node links a display, but this module was built "
			 "without KMS (XLNX_DRM_INC); no DRM device\n");
	}
	return 0;
}

static inline void vxk_kms_remove(struct vxk_kms *kms)
{
}

#endif

#endif // VORTEX_KRIA_KMS_H
