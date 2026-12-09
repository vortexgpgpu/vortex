/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * Depth-plane precision test for the vortexpipe driver.
 *
 * Window depth is affine in the screen, so a triangle's depth at a pixel is
 * fixed by its three clip-space vertices: z_w = (z0 z1 z2) M^-1 (X Y 1)^T, M's
 * columns the vertices' (X*w, Y*w, w). The test computes that plane in double
 * from the very float vertices it draws and compares it with the depth the
 * driver stores at every covered pixel centre.
 *
 * The triangles are three of Sponza's (Vulkan-Samples render_passes, frame 1,
 * draw 30, triangles 733, 729 and 599, in the camera's clip space): a wall
 * running from the horizon to behind the eye under a reversed-depth
 * projection. The far plane z <= w clips each, and the vertex the clip makes
 * has w ~ 1, so it projects 17,000 to 41,000 pixels off a 64x64 screen. A
 * depth plane solved through the screen vertices, relative to that vertex,
 * cancels its large gradient terms against the vertex's depth and missed the
 * depth on screen by 3e-5 to 5e-3 (5% to 860% of it): the wall then showed
 * through the geometry in front of it.
 *
 * Each triangle is drawn alone (depth test ALWAYS, writes on) into a
 * D32_SFLOAT and a D24_UNORM_S8_UINT attachment, and the stored depth must
 * match the plane within what the rasterizer may legally change: vertices are
 * snapped to the subPixelPrecisionBits grid (8 bits on both drivers), which
 * moves the depth at a covered pixel by at most (|dz/dx| + |dz/dy|) 2^-9; the
 * bound allows 2^-8. On top of that, in float 2^-14 of the depth, and in
 * UNORM24 X + Y + 3 units of 2^-24 at pixel (X, Y), the bound of a plane whose
 * three coefficients are each rounded to 2^-24.
 */

#include <vulkan/vulkan.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SIZE 64u

#define CHECK(x) do {                                              \
   VkResult _r = (x);                                              \
   if (_r != VK_SUCCESS) {                                         \
      fprintf(stderr, "FAILED: %s -> VkResult %d\n", #x, (int)_r); \
      return false;                                                \
   }                                                               \
} while (0)

struct ctx {
   VkPhysicalDeviceMemoryProperties mp;
   VkDevice dev;
   VkQueue queue;
   uint32_t qf;
   VkShaderModule vs, fs;
};

struct tri {
   const char *name;
   float pos[3][4];   /* clip-space x, y, z, w */
};

static const struct tri tris[] = {
   { "sponza tri 733",
     { { -375.19622802734375f, -1292.3115234375f, 1.110905647277832f, -442.5114440917969f },
       { -1148.0106201171875f, -1348.257080078125f, 0.600635290145874f, 1598.0595703125f },
       { -828.7872924804688f, -1345.741943359375f, 0.6235777139663696f, 1506.312744140625f } } },
   { "sponza tri 729",
     { { 928.0582885742188f, -1296.3504638671875f, 1.0740782022476196f, -295.23895263671875f },
       { -41.634117126464844f, -1348.181396484375f, 0.6013343334197998f, 1595.263916015625f },
       { 155.24391174316406f, -1352.2958984375f, 0.5638079643249512f, 1745.33203125f } } },
   { "sponza tri 599",
     { { 1505.8548583984375f, -395.8271179199219f, 1.1429247856140137f, -570.5562133789062f },
       { 495.4207763671875f, -468.9744567871094f, 0.47575876116752625f, 2097.440673828125f },
       { 495.4207763671875f, -460.73272705078125f, 0.4757419228553772f, 2097.508056640625f } } },
};

/* The exact window depth plane of t on a SIZE x SIZE viewport with depth range
 * [0, 1]: k[0] X + k[1] Y + k[2]. */
static void
exact_plane(const struct tri *t, double k[3])
{
   const double h = SIZE * 0.5;
   double m[3][3], z[3];
   for (int i = 0; i < 3; i++) {
      const double x = t->pos[i][0], y = t->pos[i][1], w = t->pos[i][3];
      m[0][i] = x * h + w * h;
      m[1][i] = y * h + w * h;
      m[2][i] = w;
      z[i] = t->pos[i][2];
   }
   /* k = z^T M^-1: k_r = sum_i z_i (M^-1)_{i r}, M^-1 = adj(M) / det(M). */
   double adj[3][3];
   for (int r = 0; r < 3; r++) {
      for (int c = 0; c < 3; c++) {
         const int r1 = (r + 1) % 3, r2 = (r + 2) % 3, c1 = (c + 1) % 3, c2 = (c + 2) % 3;
         adj[c][r] = m[r1][c1] * m[r2][c2] - m[r1][c2] * m[r2][c1];
      }
   }
   const double det = m[0][0] * adj[0][0] + m[0][1] * adj[1][0] + m[0][2] * adj[2][0];
   for (int r = 0; r < 3; r++)
      k[r] = (z[0] * adj[0][r] + z[1] * adj[1][r] + z[2] * adj[2][r]) / det;
}

static uint32_t *
read_spirv(const char *path, size_t *out_size)
{
   FILE *f = fopen(path, "rb");
   if (!f) { fprintf(stderr, "FAILED: cannot open %s\n", path); return NULL; }
   fseek(f, 0, SEEK_END);
   long sz = ftell(f);
   fseek(f, 0, SEEK_SET);
   uint32_t *buf = malloc((size_t)sz);
   if (buf && fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); buf = NULL; }
   fclose(f);
   if (buf) *out_size = (size_t)sz;
   return buf;
}

static uint32_t
find_mem(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits,
         VkMemoryPropertyFlags want)
{
   for (uint32_t i = 0; i < mp->memoryTypeCount; i++)
      if ((bits & (1u << i)) &&
          (mp->memoryTypes[i].propertyFlags & want) == want)
         return i;
   return UINT32_MAX;
}

static VkShaderModule
load_module(VkDevice dev, const char *path)
{
   size_t sz = 0;
   uint32_t *spv = read_spirv(path, &sz);
   if (!spv) return VK_NULL_HANDLE;
   VkShaderModuleCreateInfo smci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sz, .pCode = spv,
   };
   VkShaderModule sm = VK_NULL_HANDLE;
   if (vkCreateShaderModule(dev, &smci, NULL, &sm) != VK_SUCCESS)
      sm = VK_NULL_HANDLE;
   free(spv);
   return sm;
}

static bool
make_image(const struct ctx *x, VkFormat format, VkImageUsageFlags usage,
           VkImageAspectFlags aspect, VkImage *img, VkDeviceMemory *mem, VkImageView *view)
{
   VkImageCreateInfo imci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D, .format = format,
      .extent = { SIZE, SIZE, 1 }, .mipLevels = 1, .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   CHECK(vkCreateImage(x->dev, &imci, NULL, img));
   VkMemoryRequirements mr;
   vkGetImageMemoryRequirements(x->dev, *img, &mr);
   uint32_t mt = find_mem(&x->mp, mr.memoryTypeBits, 0);
   if (mt == UINT32_MAX) { fprintf(stderr, "FAILED: no image memory\n"); return false; }
   VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size, .memoryTypeIndex = mt,
   };
   CHECK(vkAllocateMemory(x->dev, &mai, NULL, mem));
   CHECK(vkBindImageMemory(x->dev, *img, *mem, 0));
   VkImageViewCreateInfo ivci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = *img, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = format,
      .subresourceRange = { .aspectMask = aspect, .levelCount = 1, .layerCount = 1 },
   };
   CHECK(vkCreateImageView(x->dev, &ivci, NULL, view));
   return true;
}

static bool
make_readback(const struct ctx *x, VkDeviceSize bytes, VkBuffer *buf, VkDeviceMemory *mem)
{
   VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = bytes, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };
   CHECK(vkCreateBuffer(x->dev, &bci, NULL, buf));
   VkMemoryRequirements bmr;
   vkGetBufferMemoryRequirements(x->dev, *buf, &bmr);
   uint32_t bmt = find_mem(&x->mp, bmr.memoryTypeBits,
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   if (bmt == UINT32_MAX) { fprintf(stderr, "FAILED: no host memory\n"); return false; }
   VkMemoryAllocateInfo bmai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = bmr.size, .memoryTypeIndex = bmt,
   };
   CHECK(vkAllocateMemory(x->dev, &bmai, NULL, mem));
   CHECK(vkBindBufferMemory(x->dev, *buf, *mem, 0));
   return true;
}

/* Draws t into a SIZE x SIZE colour + zfmt target and checks the depth at
 * every pixel the colour marks covered. */
static bool
run_case(const struct ctx *x, const struct tri *t, VkFormat zfmt)
{
   const VkFormat cfmt = VK_FORMAT_R8G8B8A8_UNORM;
   const bool unorm24 = zfmt == VK_FORMAT_D24_UNORM_S8_UINT;
   VkImage cimg, zimg;
   VkDeviceMemory cmem, zmem;
   VkImageView cview, zview;
   if (!make_image(x, cfmt, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                   VK_IMAGE_ASPECT_COLOR_BIT, &cimg, &cmem, &cview) ||
       !make_image(x, zfmt, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                   VK_IMAGE_ASPECT_DEPTH_BIT, &zimg, &zmem, &zview))
      return false;

   VkAttachmentDescription att[2] = {
      { .format = cfmt, .samples = VK_SAMPLE_COUNT_1_BIT,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
        .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL },
      { .format = zfmt, .samples = VK_SAMPLE_COUNT_1_BIT,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL },
   };
   VkAttachmentReference cref = { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
   VkAttachmentReference zref = { 1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
   VkSubpassDescription sub = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 1, .pColorAttachments = &cref,
      .pDepthStencilAttachment = &zref,
   };
   VkRenderPassCreateInfo rpci = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 2, .pAttachments = att,
      .subpassCount = 1, .pSubpasses = &sub,
   };
   VkRenderPass rp;
   CHECK(vkCreateRenderPass(x->dev, &rpci, NULL, &rp));

   VkImageView views[2] = { cview, zview };
   VkFramebufferCreateInfo fbci = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = rp, .attachmentCount = 2, .pAttachments = views,
      .width = SIZE, .height = SIZE, .layers = 1,
   };
   VkFramebuffer fb;
   CHECK(vkCreateFramebuffer(x->dev, &fbci, NULL, &fb));

   VkPushConstantRange pcr = { VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(t->pos) };
   VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr,
   };
   VkPipelineLayout pl;
   CHECK(vkCreatePipelineLayout(x->dev, &plci, NULL, &pl));

   VkPipelineShaderStageCreateInfo stages[2] = {
      { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = x->vs, .pName = "main" },
      { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = x->fs, .pName = "main" },
   };
   VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   VkViewport vp = { 0, 0, (float)SIZE, (float)SIZE, 0.0f, 1.0f };
   VkRect2D sc = { { 0, 0 }, { SIZE, SIZE } };
   VkPipelineViewportStateCreateInfo vps = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1, .pViewports = &vp, .scissorCount = 1, .pScissors = &sc,
   };
   VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE,
      .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f,
   };
   VkPipelineMultisampleStateCreateInfo mss = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   VkPipelineDepthStencilStateCreateInfo ds = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = VK_TRUE, .depthWriteEnable = VK_TRUE,
      .depthCompareOp = VK_COMPARE_OP_ALWAYS,
   };
   VkPipelineColorBlendAttachmentState cba = {
      .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                        VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
   };
   VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1, .pAttachments = &cba,
   };
   VkGraphicsPipelineCreateInfo gpci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .stageCount = 2, .pStages = stages,
      .pVertexInputState = &vi, .pInputAssemblyState = &ia,
      .pViewportState = &vps, .pRasterizationState = &rs,
      .pMultisampleState = &mss, .pDepthStencilState = &ds,
      .pColorBlendState = &cb, .layout = pl, .renderPass = rp,
   };
   VkPipeline pipe;
   CHECK(vkCreateGraphicsPipelines(x->dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipe));

   const VkDeviceSize bytes = (VkDeviceSize)SIZE * SIZE * 4u;
   VkBuffer cbuf, zbuf;
   VkDeviceMemory cbmem, zbmem;
   if (!make_readback(x, bytes, &cbuf, &cbmem) || !make_readback(x, bytes, &zbuf, &zbmem))
      return false;

   VkCommandPoolCreateInfo cmpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = x->qf,
   };
   VkCommandPool cp;
   CHECK(vkCreateCommandPool(x->dev, &cmpci, NULL, &cp));
   VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = cp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1,
   };
   VkCommandBuffer cmd;
   CHECK(vkAllocateCommandBuffers(x->dev, &cbai, &cmd));
   VkCommandBufferBeginInfo cbbi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   CHECK(vkBeginCommandBuffer(cmd, &cbbi));
   VkClearValue clear[2] = {
      { .color = { .float32 = { 0.0f, 0.0f, 0.0f, 1.0f } } },
      { .depthStencil = { 0.0f, 0 } },
   };
   VkRenderPassBeginInfo rpbi = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = rp, .framebuffer = fb,
      .renderArea = { { 0, 0 }, { SIZE, SIZE } },
      .clearValueCount = 2, .pClearValues = clear,
   };
   vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(t->pos), t->pos);
   vkCmdDraw(cmd, 3, 1, 0, 0);
   vkCmdEndRenderPass(cmd);
   VkBufferImageCopy cregion = {
      .imageSubresource = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .layerCount = 1 },
      .imageExtent = { SIZE, SIZE, 1 },
   };
   VkBufferImageCopy zregion = {
      .imageSubresource = { .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT, .layerCount = 1 },
      .imageExtent = { SIZE, SIZE, 1 },
   };
   vkCmdCopyImageToBuffer(cmd, cimg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, cbuf, 1, &cregion);
   vkCmdCopyImageToBuffer(cmd, zimg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, zbuf, 1, &zregion);
   CHECK(vkEndCommandBuffer(cmd));
   VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1, .pCommandBuffers = &cmd,
   };
   CHECK(vkQueueSubmit(x->queue, 1, &si, VK_NULL_HANDLE));
   CHECK(vkQueueWaitIdle(x->queue));

   double k[3];
   exact_plane(t, k);
   const double snap = (fabs(k[0]) + fabs(k[1])) * (1.0 / 256.0);
   const uint8_t *cpx;
   const uint32_t *zpx;
   CHECK(vkMapMemory(x->dev, cbmem, 0, bytes, 0, (void **)&cpx));
   CHECK(vkMapMemory(x->dev, zbmem, 0, bytes, 0, (void **)&zpx));
   unsigned covered = 0, bad = 0;
   double worst = 0.0;
   for (uint32_t y = 0; y < SIZE; y++) {
      for (uint32_t xx = 0; xx < SIZE; xx++) {
         if (cpx[(y * SIZE + xx) * 4 + 1] <= 128)
            continue;
         covered++;
         const double e = k[0] * (xx + 0.5) + k[1] * (y + 0.5) + k[2];
         const uint32_t raw = zpx[y * SIZE + xx];
         double got, err, tol;
         if (unorm24) {
            got = (double)(raw & 0xffffffu);
            err = fabs(got - e * 16777215.0);
            tol = (double)(xx + y + 3) + snap * 16777215.0;
         } else {
            float f;
            memcpy(&f, &raw, sizeof(f));
            got = f;
            err = fabs(got - e);
            tol = fabs(e) * (1.0 / 16384.0) + snap;
         }
         if (err / tol > worst)
            worst = err / tol;
         if (!(err <= tol)) {
            if (bad < 4)
               printf("  %s %s: pixel (%u,%u) depth %.9g, plane %.9g\n", t->name,
                      unorm24 ? "d24" : "d32f", xx, y, unorm24 ? got / 16777215.0 : got, e);
            bad++;
         }
      }
   }
   vkUnmapMemory(x->dev, zbmem);
   vkUnmapMemory(x->dev, cbmem);
   if (!covered) {
      printf("  %s %s: nothing drawn\n", t->name, unorm24 ? "d24" : "d32f");
      bad++;
   }

   vkDestroyCommandPool(x->dev, cp, NULL);
   vkFreeMemory(x->dev, zbmem, NULL);
   vkDestroyBuffer(x->dev, zbuf, NULL);
   vkFreeMemory(x->dev, cbmem, NULL);
   vkDestroyBuffer(x->dev, cbuf, NULL);
   vkDestroyPipeline(x->dev, pipe, NULL);
   vkDestroyPipelineLayout(x->dev, pl, NULL);
   vkDestroyFramebuffer(x->dev, fb, NULL);
   vkDestroyRenderPass(x->dev, rp, NULL);
   vkDestroyImageView(x->dev, zview, NULL);
   vkDestroyImageView(x->dev, cview, NULL);
   vkFreeMemory(x->dev, zmem, NULL);
   vkFreeMemory(x->dev, cmem, NULL);
   vkDestroyImage(x->dev, zimg, NULL);
   vkDestroyImage(x->dev, cimg, NULL);

   printf("%-16s %-5s %s (%u covered, %u wrong, worst %.3g of tolerance)\n", t->name,
          unorm24 ? "d24" : "d32f", bad ? "FAIL" : "ok", covered, bad, worst);
   return bad == 0;
}

int
main(int argc, char **argv)
{
   const char *vs_path = (argc > 1) ? argv[1] : "depthplane.vert.spv";
   const char *fs_path = (argc > 2) ? argv[2] : "depthplane.frag.spv";

   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "vortexpipe-depthplane",
      .apiVersion = VK_API_VERSION_1_1,
   };
   VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app,
   };
   VkInstance inst;
   if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) {
      fprintf(stderr, "FAILED: vkCreateInstance\n");
      return 1;
   }
   uint32_t npd = 1;
   VkPhysicalDevice pd;
   if (vkEnumeratePhysicalDevices(inst, &npd, &pd) < 0 || npd == 0) {
      fprintf(stderr, "FAILED: no physical device\n");
      return 1;
   }
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(pd, &props);
   printf("device: %s\n", props.deviceName);

   struct ctx x = { 0 };
   uint32_t nqf = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, NULL);
   VkQueueFamilyProperties *qfp = calloc(nqf, sizeof(*qfp));
   vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, qfp);
   x.qf = UINT32_MAX;
   for (uint32_t i = 0; i < nqf; i++)
      if (qfp[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) { x.qf = i; break; }
   free(qfp);
   if (x.qf == UINT32_MAX) { fprintf(stderr, "FAILED: no graphics queue\n"); return 1; }

   float prio = 1.0f;
   VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = x.qf, .queueCount = 1, .pQueuePriorities = &prio,
   };
   VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
   };
   if (vkCreateDevice(pd, &dci, NULL, &x.dev) != VK_SUCCESS) {
      fprintf(stderr, "FAILED: vkCreateDevice\n");
      return 1;
   }
   vkGetDeviceQueue(x.dev, x.qf, 0, &x.queue);
   vkGetPhysicalDeviceMemoryProperties(pd, &x.mp);
   x.vs = load_module(x.dev, vs_path);
   x.fs = load_module(x.dev, fs_path);
   if (!x.vs || !x.fs) return 1;

   const VkFormat zfmts[2] = { VK_FORMAT_D32_SFLOAT, VK_FORMAT_D24_UNORM_S8_UINT };
   unsigned failed = 0;
   for (unsigned f = 0; f < 2; f++)
      for (unsigned i = 0; i < sizeof(tris) / sizeof(tris[0]); i++)
         failed += !run_case(&x, &tris[i], zfmts[f]);

   vkDestroyShaderModule(x.dev, x.vs, NULL);
   vkDestroyShaderModule(x.dev, x.fs, NULL);
   vkDestroyDevice(x.dev, NULL);
   vkDestroyInstance(inst, NULL);

   if (failed) {
      printf("FAILED (depthplane: %u case(s) wrong)\n", failed);
      return 1;
   }
   printf("PASSED (depthplane: far-clipped reversed-depth triangles keep the exact depth plane)\n");
   return 0;
}
