/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * Geometry front-end cases, each checked pixel for pixel against a host
 * reference and each built so that a known-bad front end fails it:
 *
 *   smallcull   Tiny triangles under 4x MSAA: one around each covered sample
 *               position (away from the pixel centre), one around a pixel centre
 *               (between the four samples, so it covers none), and the same set
 *               single-sampled, where only the centre triangles cover anything.
 *               A small-primitive cull that tests only the pixel centre under
 *               MSAA, or drops every small record, loses samples; an exact one
 *               drops only the triangles that cover nothing (with GEOM=1 the
 *               Makefile requires that it dropped some).
 *   geomorder   Sixteen layers, each ONE triangle over the whole target, blended
 *               source-over at half coverage in one draw. Neighbouring records are
 *               neighbouring layers over the same pixels, so a front end that
 *               hands the walk any two of them swapped (VX_DBG_GEOM_SWAP_PAIRS)
 *               moves a channel by a quarter of the range.
 *   geomcoherent One tiny triangle per pixel, coloured by gl_PrimitiveID: half
 *               back to back, half each followed by zero-area triangles that
 *               setup culls, so a record is written long after the one before
 *               it. A first draw leaves
 *               other records at the same record addresses. A fragment shader
 *               that caches a record line before every record in it is written
 *               reads the first draw's primitive ids (a release rule that waits
 *               for fewer records, or a write acknowledged before the L2 has it).
 *   guardband   Two triangles splitting the target along y = x + 1/4: one with
 *               its vertices 100,000 pixels out, past the fixed-point snapped
 *               edges' range (setup falls back to float edges), one within it.
 *               Without the fallback the first one is lost.
 *
 * Usage: geomff <vert.spv> <frag.spv> [-c case]   (default: every case)
 */

#include <vulkan/vulkan.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

/* One vertex: window position in pixels (converted to clip space for the
 * draw's target), and a colour. */
struct vtx {
   float x, y;
   float r, g, b, a;
};

struct gpu_vtx {
   float pos[4];
   float col[4];
};

/* Fragment shader modes (push constant). */
#define FS_COLOR   0u   /* the vertex colour */
#define FS_PRIMID  1u   /* a colour hashed from gl_PrimitiveID */
#define FS_LAYERS  2u   /* the vertex colour; even layers spin first */

struct draw_desc {
   const struct vtx *v;
   uint32_t nv;
};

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
find_mem(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits, VkMemoryPropertyFlags want)
{
   for (uint32_t i = 0; i < mp->memoryTypeCount; i++)
      if ((bits & (1u << i)) && (mp->memoryTypes[i].propertyFlags & want) == want)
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
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sz, .pCode = spv,
   };
   VkShaderModule sm = VK_NULL_HANDLE;
   if (vkCreateShaderModule(dev, &smci, NULL, &sm) != VK_SUCCESS)
      sm = VK_NULL_HANDLE;
   free(spv);
   return sm;
}

static bool
alloc_bind(const struct ctx *x, VkMemoryRequirements mr, VkMemoryPropertyFlags want,
           VkDeviceMemory *mem)
{
   uint32_t t = find_mem(&x->mp, mr.memoryTypeBits, want);
   if (t == UINT32_MAX) { fprintf(stderr, "FAILED: no memory type\n"); return false; }
   VkMemoryAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = t,
   };
   CHECK(vkAllocateMemory(x->dev, &ai, NULL, mem));
   return true;
}

static bool
make_image(const struct ctx *x, uint32_t w, uint32_t h, VkSampleCountFlagBits samples,
           VkImageUsageFlags usage, VkImage *img, VkDeviceMemory *mem, VkImageView *view)
{
   VkImageCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM, .extent = { w, h, 1 }, .mipLevels = 1, .arrayLayers = 1,
      .samples = samples, .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = usage,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   CHECK(vkCreateImage(x->dev, &ci, NULL, img));
   VkMemoryRequirements mr;
   vkGetImageMemoryRequirements(x->dev, *img, &mr);
   if (!alloc_bind(x, mr, 0, mem)) return false;
   CHECK(vkBindImageMemory(x->dev, *img, *mem, 0));
   VkImageViewCreateInfo vci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = *img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_R8G8B8A8_UNORM,
      .subresourceRange = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .levelCount = 1, .layerCount = 1 },
   };
   CHECK(vkCreateImageView(x->dev, &vci, NULL, view));
   return true;
}

/* Draws `nd` draws (each a triangle list) in one render pass into a w x h RGBA8
 * target cleared to transparent black, single-sampled or 4x multisampled and
 * resolved, with or without source-over blending, and reads it back into `out`
 * (w * h * 4 bytes). */
static bool
render(const struct ctx *x, uint32_t w, uint32_t h, bool msaa, bool blend, uint32_t fs_mode,
       const struct draw_desc *draws, uint32_t nd, uint8_t *out)
{
   const VkSampleCountFlagBits ns = msaa ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_1_BIT;
   VkImage img, rimg = VK_NULL_HANDLE;
   VkDeviceMemory imem, rmem = VK_NULL_HANDLE;
   VkImageView view, rview = VK_NULL_HANDLE;
   if (!make_image(x, w, h, ns, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                   (msaa ? 0 : VK_IMAGE_USAGE_TRANSFER_SRC_BIT), &img, &imem, &view))
      return false;
   if (msaa && !make_image(x, w, h, VK_SAMPLE_COUNT_1_BIT,
                           VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                           &rimg, &rmem, &rview))
      return false;

   VkAttachmentDescription att[2] = {
      { .format = VK_FORMAT_R8G8B8A8_UNORM, .samples = ns,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = msaa ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE,
        .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
        .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .finalLayout = msaa ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
                            : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL },
      { .format = VK_FORMAT_R8G8B8A8_UNORM, .samples = VK_SAMPLE_COUNT_1_BIT,
        .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
        .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL },
   };
   VkAttachmentReference cref = { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
   VkAttachmentReference rref = { 1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
   VkSubpassDescription sub = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 1, .pColorAttachments = &cref,
      .pResolveAttachments = msaa ? &rref : NULL,
   };
   VkRenderPassCreateInfo rpci = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = msaa ? 2u : 1u, .pAttachments = att, .subpassCount = 1, .pSubpasses = &sub,
   };
   VkRenderPass rp;
   CHECK(vkCreateRenderPass(x->dev, &rpci, NULL, &rp));
   VkImageView views[2] = { view, rview };
   VkFramebufferCreateInfo fbci = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, .renderPass = rp,
      .attachmentCount = msaa ? 2u : 1u, .pAttachments = views, .width = w, .height = h, .layers = 1,
   };
   VkFramebuffer fb;
   CHECK(vkCreateFramebuffer(x->dev, &fbci, NULL, &fb));

   VkPushConstantRange pcr = { VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(uint32_t) };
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
   VkVertexInputBindingDescription vb = { 0, sizeof(struct gpu_vtx), VK_VERTEX_INPUT_RATE_VERTEX };
   VkVertexInputAttributeDescription va[2] = {
      { 0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0 },
      { 1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16 },
   };
   VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
      .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &vb,
      .vertexAttributeDescriptionCount = 2, .pVertexAttributeDescriptions = va,
   };
   VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   VkViewport vp = { 0, 0, (float)w, (float)h, 0.0f, 1.0f };
   VkRect2D sc = { { 0, 0 }, { w, h } };
   VkPipelineViewportStateCreateInfo vps = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1, .pViewports = &vp, .scissorCount = 1, .pScissors = &sc,
   };
   VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE,
      .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f,
   };
   VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = ns,
   };
   VkPipelineColorBlendAttachmentState cba = {
      .blendEnable = blend ? VK_TRUE : VK_FALSE,
      .srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA,
      .dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, .colorBlendOp = VK_BLEND_OP_ADD,
      .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE, .dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
      .alphaBlendOp = VK_BLEND_OP_ADD,
      .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                        VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
   };
   VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1, .pAttachments = &cba,
   };
   VkGraphicsPipelineCreateInfo gpci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .stageCount = 2, .pStages = stages,
      .pVertexInputState = &vi, .pInputAssemblyState = &ia, .pViewportState = &vps,
      .pRasterizationState = &rs, .pMultisampleState = &ms, .pColorBlendState = &cb,
      .layout = pl, .renderPass = rp, .subpass = 0,
   };
   VkPipeline pipe;
   CHECK(vkCreateGraphicsPipelines(x->dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipe));

   /* Vertex buffer: every draw's vertices in clip space, back to back. */
   uint32_t total = 0;
   for (uint32_t d = 0; d < nd; d++)
      total += draws[d].nv;
   VkBufferCreateInfo vbci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = (VkDeviceSize)total * sizeof(struct gpu_vtx), .usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
   };
   VkBuffer vbuf;
   CHECK(vkCreateBuffer(x->dev, &vbci, NULL, &vbuf));
   VkMemoryRequirements vmr;
   vkGetBufferMemoryRequirements(x->dev, vbuf, &vmr);
   VkDeviceMemory vmem;
   if (!alloc_bind(x, vmr, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                   &vmem))
      return false;
   CHECK(vkBindBufferMemory(x->dev, vbuf, vmem, 0));
   struct gpu_vtx *gv;
   CHECK(vkMapMemory(x->dev, vmem, 0, vbci.size, 0, (void **)&gv));
   for (uint32_t d = 0, k = 0; d < nd; d++) {
      for (uint32_t i = 0; i < draws[d].nv; i++, k++) {
         const struct vtx *s = &draws[d].v[i];
         /* Window to NDC; the viewport maps it back exactly for these sizes. */
         gv[k].pos[0] = s->x * (2.0f / (float)w) - 1.0f;
         gv[k].pos[1] = s->y * (2.0f / (float)h) - 1.0f;
         gv[k].pos[2] = 0.5f;
         gv[k].pos[3] = 1.0f;
         gv[k].col[0] = s->r; gv[k].col[1] = s->g; gv[k].col[2] = s->b; gv[k].col[3] = s->a;
      }
   }
   vkUnmapMemory(x->dev, vmem);

   const VkDeviceSize bytes = (VkDeviceSize)w * h * 4;
   VkBufferCreateInfo rbci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = bytes,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };
   VkBuffer rb;
   CHECK(vkCreateBuffer(x->dev, &rbci, NULL, &rb));
   VkMemoryRequirements bmr;
   vkGetBufferMemoryRequirements(x->dev, rb, &bmr);
   VkDeviceMemory bmem;
   if (!alloc_bind(x, bmr, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                   &bmem))
      return false;
   CHECK(vkBindBufferMemory(x->dev, rb, bmem, 0));

   VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = x->qf,
   };
   VkCommandPool cp;
   CHECK(vkCreateCommandPool(x->dev, &cpci, NULL, &cp));
   VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cp,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1,
   };
   VkCommandBuffer cmd;
   CHECK(vkAllocateCommandBuffers(x->dev, &cbai, &cmd));
   VkCommandBufferBeginInfo cbbi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   CHECK(vkBeginCommandBuffer(cmd, &cbbi));
   VkClearValue clear = { .color = { .float32 = { 0.0f, 0.0f, 0.0f, 0.0f } } };
   VkRenderPassBeginInfo rpbi = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, .renderPass = rp, .framebuffer = fb,
      .renderArea = { { 0, 0 }, { w, h } }, .clearValueCount = 1, .pClearValues = &clear,
   };
   vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(uint32_t), &fs_mode);
   VkDeviceSize zero = 0;
   vkCmdBindVertexBuffers(cmd, 0, 1, &vbuf, &zero);
   for (uint32_t d = 0, first = 0; d < nd; first += draws[d].nv, d++)
      vkCmdDraw(cmd, draws[d].nv, 1, first, 0);
   vkCmdEndRenderPass(cmd);
   VkBufferImageCopy region = {
      .imageSubresource = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .layerCount = 1 },
      .imageExtent = { w, h, 1 },
   };
   vkCmdCopyImageToBuffer(cmd, msaa ? rimg : img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &region);
   CHECK(vkEndCommandBuffer(cmd));
   VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd,
   };
   CHECK(vkQueueSubmit(x->queue, 1, &si, VK_NULL_HANDLE));
   CHECK(vkQueueWaitIdle(x->queue));

   void *px;
   CHECK(vkMapMemory(x->dev, bmem, 0, bytes, 0, &px));
   memcpy(out, px, (size_t)bytes);
   vkUnmapMemory(x->dev, bmem);

   vkDestroyCommandPool(x->dev, cp, NULL);
   vkFreeMemory(x->dev, bmem, NULL);
   vkDestroyBuffer(x->dev, rb, NULL);
   vkFreeMemory(x->dev, vmem, NULL);
   vkDestroyBuffer(x->dev, vbuf, NULL);
   vkDestroyPipeline(x->dev, pipe, NULL);
   vkDestroyPipelineLayout(x->dev, pl, NULL);
   vkDestroyFramebuffer(x->dev, fb, NULL);
   vkDestroyRenderPass(x->dev, rp, NULL);
   vkDestroyImageView(x->dev, view, NULL);
   vkFreeMemory(x->dev, imem, NULL);
   vkDestroyImage(x->dev, img, NULL);
   if (msaa) {
      vkDestroyImageView(x->dev, rview, NULL);
      vkFreeMemory(x->dev, rmem, NULL);
      vkDestroyImage(x->dev, rimg, NULL);
   }
   return true;
}

/* Counts the pixels of `got` that differ from `want` by more than `tol` in any
 * channel, printing the first few. */
static unsigned
compare(const char *name, const uint8_t *got, const uint8_t *want, uint32_t w, uint32_t h, int tol)
{
   unsigned bad = 0;
   for (uint32_t i = 0; i < w * h; i++) {
      for (int c = 0; c < 4; c++) {
         if (abs((int)got[4 * i + c] - (int)want[4 * i + c]) > tol) {
            if (bad < 4)
               printf("  %s: pixel (%u,%u) got %u,%u,%u,%u want %u,%u,%u,%u\n", name, i % w, i / w,
                      got[4 * i], got[4 * i + 1], got[4 * i + 2], got[4 * i + 3],
                      want[4 * i], want[4 * i + 1], want[4 * i + 2], want[4 * i + 3]);
            bad++;
            break;
         }
      }
   }
   return bad;
}

static void
tri_around(struct vtx *v, float cx, float cy, float rad, const float col[4])
{
   const float p[3][2] = { { cx - rad, cy - rad }, { cx + rad, cy - rad }, { cx, cy + rad } };
   for (int k = 0; k < 3; k++) {
      v[k].x = p[k][0]; v[k].y = p[k][1];
      v[k].r = col[0]; v[k].g = col[1]; v[k].b = col[2]; v[k].a = col[3];
   }
}

/* ---- smallcull ---- */

#define SC_W 16u
#define SC_H 16u
/* The 4x pattern's sample positions within a pixel (GFX_MSAA4_SAMPLE_DX16/DY16
 * in sixteenths from the centre). */
static const float sample_pos[4][2] = {
   { 0.375f, 0.125f }, { 0.875f, 0.375f }, { 0.125f, 0.625f }, { 0.625f, 0.875f },
};

/* Pixel (x, y)'s colour channel c, a multiple of 4 so a one-sample resolve is exact. */
static uint8_t
sc_chan(uint32_t x, uint32_t y, int c)
{
   return (uint8_t)(4u * ((x * 7u + y * 13u + (uint32_t)c * 29u) % 64u));
}

/* Which samples pixel (x, y) gets a triangle around (bit k), and whether it
 * gets one around its centre too. */
static uint32_t
sc_samples(uint32_t x, uint32_t y)
{
   return (x + 3u * y) % 5u == 0 ? 0u : (1u << ((x + y) % 4u)) | ((x % 3u == 0) ? (1u << ((y + 2u) % 4u)) : 0u);
}

static bool
sc_centre(uint32_t x, uint32_t y)
{
   return (x * 5u + y) % 3u != 1u;
}

static bool
case_smallcull(const struct ctx *x)
{
   struct vtx *v = malloc(sizeof(struct vtx) * 3 * SC_W * SC_H * 5);
   uint32_t n = 0;
   for (uint32_t py = 0; py < SC_H; py++) {
      for (uint32_t px = 0; px < SC_W; px++) {
         const float col[4] = { sc_chan(px, py, 0) / 255.0f, sc_chan(px, py, 1) / 255.0f,
                                sc_chan(px, py, 2) / 255.0f, 1.0f };
         const uint32_t m = sc_samples(px, py);
         for (int k = 0; k < 4; k++)
            if (m & (1u << k))
               tri_around(&v[3 * n++], (float)px + sample_pos[k][0], (float)py + sample_pos[k][1],
                          0.0625f, col);
         if (sc_centre(px, py))
            tri_around(&v[3 * n++], (float)px + 0.5f, (float)py + 0.5f, 0.0625f, col);
      }
   }
   struct draw_desc d = { v, 3 * n };
   uint8_t *got = malloc(SC_W * SC_H * 4), *want = malloc(SC_W * SC_H * 4);
   bool ok = true;
   for (int pass = 0; pass < 2; pass++) {
      const bool msaa = pass == 0;
      if (!render(x, SC_W, SC_H, msaa, false, FS_COLOR, &d, 1, got)) { ok = false; break; }
      for (uint32_t py = 0; py < SC_H; py++) {
         for (uint32_t px = 0; px < SC_W; px++) {
            uint8_t *o = &want[4 * (py * SC_W + px)];
            /* 4x: the covered samples' share of the colour (the centre triangle
             * covers none). 1x: the centre triangle alone covers the pixel. */
            const uint32_t covered = msaa ? (uint32_t)__builtin_popcount(sc_samples(px, py))
                                          : (sc_centre(px, py) ? 4u : 0u);
            for (int c = 0; c < 3; c++)
               o[c] = (uint8_t)(sc_chan(px, py, c) * covered / 4u);
            o[3] = (uint8_t)(255u * covered / 4u);
         }
      }
      const char *name = msaa ? "smallcull 4x" : "smallcull 1x";
      unsigned bad = compare(name, got, want, SC_W, SC_H, 1);
      printf("%s: %u triangles, %u/%u pixels wrong\n", name, n, bad, SC_W * SC_H);
      ok = ok && bad == 0;
   }
   free(got); free(want); free(v);
   return ok;
}

/* ---- geomorder ---- */

#define GO_W 16u
#define GO_H 16u
#define GO_LAYERS 16u

static float go_chan(uint32_t k, uint32_t c) { return (float)((k >> c) & 1u); }

static bool
case_geomorder(const struct ctx *x)
{
   struct vtx v[3 * GO_LAYERS];
   for (uint32_t k = 0; k < GO_LAYERS; k++) {
      /* One triangle over the whole target: (-W, -H), (3W, -H), (-W, 3H). */
      const float p[3][2] = { { -(float)GO_W, -(float)GO_H }, { 3.0f * GO_W, -(float)GO_H },
                              { -(float)GO_W, 3.0f * GO_H } };
      for (int i = 0; i < 3; i++) {
         struct vtx *o = &v[3 * k + i];
         o->x = p[i][0]; o->y = p[i][1];
         o->r = go_chan(k, 0); o->g = go_chan(k, 1); o->b = go_chan(k, 2);
         o->a = 0.5f;
         /* The layer index rides the alpha's low bits for the spin choice: the
          * shader takes it from gl_PrimitiveID instead. */
      }
   }
   struct draw_desc d = { v, 3 * GO_LAYERS };
   uint8_t *got = malloc(GO_W * GO_H * 4), *want = malloc(GO_W * GO_H * 4);
   bool ok = render(x, GO_W, GO_H, false, true, FS_LAYERS, &d, 1, got);
   if (ok) {
      const float alpha = 128.0f / 255.0f;
      float ch[3] = { 0, 0, 0 };
      for (uint32_t k = 0; k < GO_LAYERS; k++)
         for (uint32_t c = 0; c < 3; c++)
            ch[c] = go_chan(k, c) * alpha + ch[c] * (1.0f - alpha);
      for (uint32_t i = 0; i < GO_W * GO_H; i++) {
         for (uint32_t c = 0; c < 3; c++)
            want[4 * i + c] = (uint8_t)lrintf(ch[c] * 255.0f);
         want[4 * i + 3] = got[4 * i + 3];   /* alpha: ONE, ZERO -- the last layer's */
      }
      /* Each blend step rounds to an 8-bit step: allow three. A swapped pair of
       * layers is off by a quarter of the range or more. */
      unsigned bad = compare("geomorder", got, want, GO_W, GO_H, 3);
      printf("geomorder: %u layers, %u/%u pixels out of order\n", GO_LAYERS, bad, GO_W * GO_H);
      ok = bad == 0;
   }
   free(got); free(want);
   return ok;
}

/* ---- geomcoherent ---- */

#define GC_W 16u
#define GC_H 16u
#define GC_GAP 255u  /* zero-area triangles after each pixel's in the second half */

/* The colour the fragment shader hashes from gl_PrimitiveID (geomff.frag). */
static void
primid_color(uint32_t id, uint8_t o[4])
{
   uint32_t h = id * 2654435761u;
   h ^= h >> 15;
   o[0] = (uint8_t)(h & 0xffu);
   o[1] = (uint8_t)((h >> 8) & 0xffu);
   o[2] = (uint8_t)((h >> 16) & 0xffu);
   o[3] = 255u;
}

static bool
case_geomcoherent(const struct ctx *x)
{
   const float white[4] = { 1, 1, 1, 1 };
   const uint32_t np = GC_W * GC_H;
   /* Draw 1: one zero-area triangle, then one per pixel: record r holds
    * primitive r + 1. Draw 2: the first half of the pixels back to back (records
    * a few cycles apart, so a fragment reads its record right after its
    * release), then each pixel's triangle followed by GC_GAP zero-area ones (a
    * record written long after the one before it). */
   struct vtx *v1 = malloc(sizeof(struct vtx) * 3 * (np + 1));
   struct vtx *v2 = malloc(sizeof(struct vtx) * 3 * np * (GC_GAP + 1));
   uint32_t *want_id = malloc(sizeof(uint32_t) * np);
   uint32_t n1 = 0, n2 = 0;
   tri_around(&v1[3 * n1++], 0.5f, 0.5f, 0.0f, white);
   for (uint32_t p = 0; p < np; p++) {
      const float cx = (float)(p % GC_W) + 0.5f, cy = (float)(p / GC_W) + 0.5f;
      tri_around(&v1[3 * n1++], cx, cy, 0.25f, white);
      want_id[p] = n2;
      tri_around(&v2[3 * n2++], cx, cy, 0.25f, white);
      for (uint32_t g = 0; p >= np / 2 && g < GC_GAP; g++)
         tri_around(&v2[3 * n2++], cx, cy, 0.0f, white);
   }
   struct draw_desc d[2] = { { v1, 3 * n1 }, { v2, 3 * n2 } };
   uint8_t *got = malloc(np * 4), *want = malloc(np * 4);
   bool ok = render(x, GC_W, GC_H, false, false, FS_PRIMID, d, 2, got);
   if (ok) {
      for (uint32_t p = 0; p < np; p++)
         primid_color(want_id[p], &want[4 * p]);
      unsigned bad = compare("geomcoherent", got, want, GC_W, GC_H, 0);
      printf("geomcoherent: %u records after %u, %u/%u pixels read a stale record\n", np, np, bad, np);
      ok = bad == 0;
   }
   free(got); free(want); free(v1); free(v2); free(want_id);
   return ok;
}

/* ---- guardband ---- */

#define GB_W 32u
#define GB_H 32u

static bool
case_guardband(const struct ctx *x)
{
   const float red[4] = { 1, 0, 0, 1 }, green[4] = { 0, 1, 0, 1 };
   const float c = 0.25f, far = 100000.0f, near = 1000.0f;
   /* Below y = x + c (j <= i at the pixel centres), its vertices 100,000 px out;
    * above it, within the fixed-point range. */
   const float t1[3][2] = { { -far, -far + c }, { far, far + c }, { far, -far } };
   const float t2[3][2] = { { -near, -near + c }, { near, near + c }, { -near, near } };
   struct vtx v[6];
   for (int k = 0; k < 3; k++) {
      v[k] = (struct vtx){ t1[k][0], t1[k][1], red[0], red[1], red[2], red[3] };
      v[3 + k] = (struct vtx){ t2[k][0], t2[k][1], green[0], green[1], green[2], green[3] };
   }
   struct draw_desc d = { v, 6 };
   uint8_t *got = malloc(GB_W * GB_H * 4), *want = malloc(GB_W * GB_H * 4);
   bool ok = render(x, GB_W, GB_H, false, false, FS_COLOR, &d, 1, got);
   if (ok) {
      for (uint32_t j = 0; j < GB_H; j++)
         for (uint32_t i = 0; i < GB_W; i++) {
            uint8_t *o = &want[4 * (j * GB_W + i)];
            const bool below = j <= i;
            o[0] = below ? 255 : 0; o[1] = below ? 0 : 255; o[2] = 0; o[3] = 255;
         }
      unsigned bad = compare("guardband", got, want, GB_W, GB_H, 0);
      printf("guardband: %u/%u pixels wrong (vertices %.0f px out: float edges)\n", bad,
             GB_W * GB_H, (double)far);
      ok = bad == 0;
   }
   free(got); free(want);
   return ok;
}

int
main(int argc, char **argv)
{
   const char *vs_path = (argc > 1) ? argv[1] : "geomff.vert.spv";
   const char *fs_path = (argc > 2) ? argv[2] : "geomff.frag.spv";
   const char *only = NULL;
   for (int i = 3; i + 1 < argc; i++)
      if (!strcmp(argv[i], "-c"))
         only = argv[i + 1];

   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "vortexpipe-geomff",
      .apiVersion = VK_API_VERSION_1_1,
   };
   VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
   VkInstance inst;
   if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) { fprintf(stderr, "FAILED: vkCreateInstance\n"); return 1; }
   uint32_t npd = 1;
   VkPhysicalDevice pd;
   if (vkEnumeratePhysicalDevices(inst, &npd, &pd) < 0 || npd == 0) { fprintf(stderr, "FAILED: no device\n"); return 1; }
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(pd, &props);
   printf("device: %s\n", props.deviceName);
   VkPhysicalDeviceFeatures have;
   vkGetPhysicalDeviceFeatures(pd, &have);
   if (!have.geometryShader) { fprintf(stderr, "FAILED: gl_PrimitiveID needs geometryShader\n"); return 1; }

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
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = x.qf,
      .queueCount = 1, .pQueuePriorities = &prio,
   };
   VkPhysicalDeviceFeatures want = { .geometryShader = VK_TRUE };
   VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci, .pEnabledFeatures = &want,
   };
   if (vkCreateDevice(pd, &dci, NULL, &x.dev) != VK_SUCCESS) { fprintf(stderr, "FAILED: vkCreateDevice\n"); return 1; }
   vkGetDeviceQueue(x.dev, x.qf, 0, &x.queue);
   vkGetPhysicalDeviceMemoryProperties(pd, &x.mp);
   x.vs = load_module(x.dev, vs_path);
   x.fs = load_module(x.dev, fs_path);
   if (!x.vs || !x.fs) return 1;

   static const struct { const char *name; bool (*fn)(const struct ctx *); } cases[] = {
      { "smallcull", case_smallcull }, { "geomorder", case_geomorder },
      { "geomcoherent", case_geomcoherent }, { "guardband", case_guardband },
   };
   unsigned run = 0, failed = 0;
   for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
      if (only && strcmp(only, cases[i].name))
         continue;
      run++;
      if (!cases[i].fn(&x)) {
         printf("case %s FAILED\n", cases[i].name);
         failed++;
      }
   }
   vkDestroyShaderModule(x.dev, x.vs, NULL);
   vkDestroyShaderModule(x.dev, x.fs, NULL);
   vkDestroyDevice(x.dev, NULL);
   vkDestroyInstance(inst, NULL);
   if (!run) { printf("FAILED: no case %s\n", only ? only : ""); return 1; }
   if (failed) { printf("FAILED (geomff: %u of %u cases)\n", failed, run); return 1; }
   printf("PASSED (geomff: %u cases)\n", run);
   return 0;
}
