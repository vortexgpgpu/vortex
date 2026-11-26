// SPDX-License-Identifier: GPL-2.0-only OR Apache-2.0
// Copyright © 2019-2023
//
// The Vortex display engine as a KMS CRTC on the Kria DisplayPort.
//
// The engine sits in the PL and feeds the PS DisplayPort subsystem's live
// video input. Its registers are DCRs that only the command processor
// reaches, and the command ring belongs to user space, so this CRTC never
// programs the engine. What it owns is the link: on enable it hands the mode
// to the DisplayPort subsystem's live-video layer, which sets the live pixel
// clock (the clock the engine's video side runs on) and the stream timing,
// and the DisplayPort encoder then trains the link. User space reads the
// CRTC's mode through the standard DRM API and programs the engine with the
// same timing.
//
// The Xilinx DisplayPort driver of this kernel takes an external CRTC through
// the xlnx DRM pipeline: the CRTC's device creates the DRM device from its
// graph, in which the DisplayPort subsystem is the encoder and connector, and
// drives the subsystem's live layer as an xlnx bridge.

#include <linux/component.h>
#include <linux/of.h>
#include <linux/platform_device.h>
#include <linux/slab.h>
#include <video/videomode.h>

#include <drm/drm_atomic.h>
#include <drm/drm_atomic_helper.h>
#include <drm/drm_crtc.h>
#include <drm/drm_device.h>
#include <drm/drm_fourcc.h>
#include <drm/drm_modes.h>
#include <drm/drm_modeset_helper_vtables.h>
#include <drm/drm_plane.h>
#include <drm/drm_vblank.h>
#include <uapi/linux/media-bus-format.h>

#include "xlnx_bridge.h"
#include "xlnx_crtc.h"
#include "xlnx_drv.h"

#include "vortex_kria_kms.h"

// The display engine's timing registers hold 16-bit counts.
#define VXK_KMS_MAX_DIM     4096
#define VXK_KMS_MAX_TOTAL   0xffff
// Line pitch the engine requires, in bytes.
#define VXK_KMS_PITCH_ALIGN 64

struct vxk_kms {
	struct device          *dev;
	struct platform_device *master;
	struct xlnx_bridge     *live;
	struct xlnx_crtc        xcrtc;
	struct drm_plane        plane;
	bool                    live_on;
};

static const u32 vxk_kms_formats[] = { DRM_FORMAT_XRGB8888 };

static struct vxk_kms *crtc_to_kms(struct drm_crtc *crtc)
{
	return container_of(to_xlnx_crtc(crtc), struct vxk_kms, xcrtc);
}

// The primary plane takes framebuffers so that mode setting works as for any
// CRTC (a modeset with an fb, fbdev emulation lighting the link at boot), but
// it never scans them out: the engine shows what user space presents through
// the command processor.
static int vxk_kms_plane_atomic_check(struct drm_plane *plane, struct drm_atomic_state *state)
{
	struct drm_plane_state *ps = drm_atomic_get_new_plane_state(state, plane);
	struct drm_crtc_state *cs;

	if (ps->crtc == NULL) {
		return 0;
	}
	cs = drm_atomic_get_new_crtc_state(state, ps->crtc);
	return drm_atomic_helper_check_plane_state(ps, cs, DRM_PLANE_NO_SCALING,
						   DRM_PLANE_NO_SCALING, false, true);
}

static void vxk_kms_plane_atomic_update(struct drm_plane *plane, struct drm_atomic_state *state)
{
}

static const struct drm_plane_helper_funcs vxk_kms_plane_helper_funcs = {
	.atomic_check  = vxk_kms_plane_atomic_check,
	.atomic_update = vxk_kms_plane_atomic_update,
};

static const struct drm_plane_funcs vxk_kms_plane_funcs = {
	.update_plane           = drm_atomic_helper_update_plane,
	.disable_plane          = drm_atomic_helper_disable_plane,
	.destroy                = drm_plane_cleanup,
	.reset                  = drm_atomic_helper_plane_reset,
	.atomic_duplicate_state = drm_atomic_helper_plane_duplicate_state,
	.atomic_destroy_state   = drm_atomic_helper_plane_destroy_state,
};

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

static void vxk_kms_send_event(struct drm_crtc *crtc)
{
	struct drm_pending_vblank_event *event = crtc->state->event;

	// No vblank interrupt reaches the kernel: events complete at commit.
	if (event != NULL) {
		crtc->state->event = NULL;
		spin_lock_irq(&crtc->dev->event_lock);
		drm_crtc_send_vblank_event(crtc, event);
		spin_unlock_irq(&crtc->dev->event_lock);
	}
}

static void vxk_kms_crtc_atomic_enable(struct drm_crtc *crtc, struct drm_atomic_state *state)
{
	struct vxk_kms *kms = crtc_to_kms(crtc);
	struct drm_display_mode *mode = &crtc->state->adjusted_mode;
	struct videomode vm;
	int ret;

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
	dev_info(kms->dev, "DisplayPort live input at " DRM_MODE_FMT "\n", DRM_MODE_ARG(mode));
}

static void vxk_kms_crtc_atomic_disable(struct drm_crtc *crtc, struct drm_atomic_state *state)
{
	struct vxk_kms *kms = crtc_to_kms(crtc);

	if (kms->live_on) {
		xlnx_bridge_disable(kms->live);
		kms->live_on = false;
	}
	vxk_kms_send_event(crtc);
}

static void vxk_kms_crtc_atomic_flush(struct drm_crtc *crtc, struct drm_atomic_state *state)
{
	vxk_kms_send_event(crtc);
}

static int vxk_kms_crtc_atomic_check(struct drm_crtc *crtc, struct drm_atomic_state *state)
{
	return drm_atomic_add_affected_planes(state, crtc);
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
};

static u32 vxk_kms_get_format(struct xlnx_crtc *xcrtc)
{
	return DRM_FORMAT_XRGB8888;
}

static unsigned int vxk_kms_get_align(struct xlnx_crtc *xcrtc)
{
	return VXK_KMS_PITCH_ALIGN;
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

int vxk_kms_probe(struct platform_device *pdev, struct vxk_kms **out)
{
	struct device *dev = &pdev->dev;
	struct device_node *dp_node;
	struct vxk_kms *kms;
	int ret;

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
	kms->dev = dev;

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
	xlnx_drm_pipeline_exit(kms->master);
	component_del(kms->dev, &vxk_kms_component_ops);
	of_xlnx_bridge_put(kms->live);
}
