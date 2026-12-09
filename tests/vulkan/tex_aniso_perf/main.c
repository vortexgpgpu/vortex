/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * PERF WORKLOAD ONLY: the one check is that the plane drew (no pixel oracle), so
 * it is kept out of the suite and CI; tests/vulkan/tex_aniso_ff is the
 * correctness test for the same path.
 *
 * Anisotropic-filtering workload: a textured ground plane
 * receding toward the horizon, so the footprint's anisotropy grows from about 2
 * at the bottom of the frame to far past 16 near the top, sampled with
 * maxAnisotropy TEXAN_N (1 = isotropic). Two scenes:
 *
 *   plane     one 512x512 RGBA8 mipmapped detail texture, trilinear (or the
 *             TEXAN_MIP filter), repeat
 *   material  a Q2RTX-style material lookup: an albedo and a normal map, both
 *             anisotropic and trilinear, the normal map at twice the frequency,
 *             lit by one directional light
 *
 * The image is written raw (RGBA8, row-major) to TEXAN_DUMP when set, so runs on
 * different drivers (vortexpipe on SimX, lavapipe) can be compared pixel by
 * pixel. Environment:
 *   TEXAN_N      maxAnisotropy (default 16)
 *   TEXAN_SCENE  plane | material (default plane)
 *   TEXAN_SIZE   framebuffer edge in pixels (default 128)
 *   TEXAN_MIP    linear | nearest (mipmapMode, default linear)
 *   TEXAN_DUMP   output path for the raw image
 *   TEXAN_DRAWS  how many times the draw is recorded (default 1)
 */

#include <vulkan/vulkan.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FB_FORMAT VK_FORMAT_R8G8B8A8_UNORM
#define TEX_N     512u
#define LEVELS    10u

#define CHECK(x) do {                                              \
   VkResult _r = (x);                                              \
   if (_r != VK_SUCCESS) {                                         \
      fprintf(stderr, "FAILED: %s -> VkResult %d\n", #x, (int)_r); \
      return 1;                                                    \
   }                                                               \
} while (0)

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
   if (out_size) *out_size = (size_t)sz;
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

/* Deterministic hash noise. */
static uint32_t
hash32(uint32_t x)
{
   x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
   return x;
}

/* Level 0 of the two textures; the levels above are box-filtered. The albedo is
 * a brick pattern with mortar lines and per-brick tint plus fine grain -- detail
 * at every scale, so a wrong level or footprint shows. The normal map is
 * encoded tangent-space bumps. */
static void
fill_level0(uint8_t *t, uint32_t which)
{
   for (uint32_t y = 0; y < TEX_N; y++) {
      for (uint32_t x = 0; x < TEX_N; x++) {
         uint8_t *p = t + ((size_t)y * TEX_N + x) * 4;
         if (which == 0) {
            const uint32_t row = y / 32u, bx = (x + (row & 1u) * 32u) / 64u;
            const bool mortar = (y % 32u) < 3u || ((x + (row & 1u) * 32u) % 64u) < 3u;
            const uint32_t h = hash32(row * 977u + bx * 131u);
            const uint32_t g = hash32(y * TEX_N + x) & 0x1fu;
            if (mortar) {
               p[0] = (uint8_t)(200 + (g >> 1)); p[1] = (uint8_t)(200 + (g >> 1)); p[2] = (uint8_t)(190 + (g >> 1));
            } else {
               p[0] = (uint8_t)(120 + (h & 0x5f) + g);
               p[1] = (uint8_t)(40 + ((h >> 8) & 0x3f) + g);
               p[2] = (uint8_t)(20 + ((h >> 16) & 0x1f) + g);
            }
            p[3] = 255;
         } else {
            const float fx = (float)(x % 64u) / 64.0f - 0.5f, fy = (float)(y % 64u) / 64.0f - 0.5f;
            const float nx = fx * 1.6f, ny = fy * 1.6f;
            const uint32_t g = hash32(x * 7919u + y) & 0xfu;
            p[0] = (uint8_t)(128 + (int)(nx * 127.0f) + (int)g - 8);
            p[1] = (uint8_t)(128 + (int)(ny * 127.0f) + (int)g - 8);
            p[2] = 230;
            p[3] = 255;
         }
      }
   }
}

static VkDeviceSize
fill_chain(uint8_t *chain, VkDeviceSize offs[LEVELS], uint32_t which)
{
   VkDeviceSize off = 0;
   fill_level0(chain, which);
   offs[0] = 0;
   off = (VkDeviceSize)TEX_N * TEX_N * 4;
   for (uint32_t l = 1; l < LEVELS; l++) {
      const uint32_t n = TEX_N >> l, pn = n * 2u;
      const uint8_t *src = chain + offs[l - 1];
      uint8_t *dst = chain + off;
      offs[l] = off;
      for (uint32_t y = 0; y < n; y++)
         for (uint32_t x = 0; x < n; x++)
            for (uint32_t c = 0; c < 4; c++) {
               const uint32_t s = src[((2 * y) * pn + 2 * x) * 4 + c] + src[((2 * y) * pn + 2 * x + 1) * 4 + c] +
                                  src[((2 * y + 1) * pn + 2 * x) * 4 + c] + src[((2 * y + 1) * pn + 2 * x + 1) * 4 + c];
               dst[(y * n + x) * 4 + c] = (uint8_t)((s + 2) / 4);
            }
      off += (VkDeviceSize)n * n * 4;
   }
   return off;
}

struct texture {
   VkImage image;
   VkDeviceMemory mem;
   VkImageView view;
   VkBuffer staging;
   VkDeviceMemory smem;
   VkDeviceSize offs[LEVELS];
};

static int
make_texture(VkDevice dev, const VkPhysicalDeviceMemoryProperties *mp, struct texture *tx,
             uint32_t which)
{
   static uint8_t chain[(TEX_N * TEX_N * 4 * 4) / 3 + 64];
   const VkDeviceSize bytes = fill_chain(chain, tx->offs, which);
   VkImageCreateInfo tci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM, .extent = { TEX_N, TEX_N, 1 }, .mipLevels = LEVELS,
      .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   CHECK(vkCreateImage(dev, &tci, NULL, &tx->image));
   VkMemoryRequirements mr;
   vkGetImageMemoryRequirements(dev, tx->image, &mr);
   VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size,
      .memoryTypeIndex = find_mem(mp, mr.memoryTypeBits, 0),
   };
   CHECK(vkAllocateMemory(dev, &mai, NULL, &tx->mem));
   CHECK(vkBindImageMemory(dev, tx->image, tx->mem, 0));
   VkImageViewCreateInfo vci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = tx->image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_R8G8B8A8_UNORM,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, LEVELS, 0, 1 },
   };
   CHECK(vkCreateImageView(dev, &vci, NULL, &tx->view));
   VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = bytes,
      .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
   };
   CHECK(vkCreateBuffer(dev, &bci, NULL, &tx->staging));
   VkMemoryRequirements smr;
   vkGetBufferMemoryRequirements(dev, tx->staging, &smr);
   VkMemoryAllocateInfo smai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = smr.size,
      .memoryTypeIndex = find_mem(mp, smr.memoryTypeBits,
         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
   };
   CHECK(vkAllocateMemory(dev, &smai, NULL, &tx->smem));
   CHECK(vkBindBufferMemory(dev, tx->staging, tx->smem, 0));
   void *p;
   CHECK(vkMapMemory(dev, tx->smem, 0, bytes, 0, &p));
   memcpy(p, chain, bytes);
   vkUnmapMemory(dev, tx->smem);
   return 0;
}

static void
upload_texture(VkCommandBuffer cmd, const struct texture *tx)
{
   VkImageMemoryBarrier to_dst = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = tx->image, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, LEVELS, 0, 1 },
      .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
   };
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        0, 0, NULL, 0, NULL, 1, &to_dst);
   VkBufferImageCopy copies[LEVELS];
   for (uint32_t l = 0; l < LEVELS; l++)
      copies[l] = (VkBufferImageCopy){
         .bufferOffset = tx->offs[l],
         .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, l, 0, 1 },
         .imageExtent = { TEX_N >> l, TEX_N >> l, 1 },
      };
   vkCmdCopyBufferToImage(cmd, tx->staging, tx->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                          LEVELS, copies);
   VkImageMemoryBarrier to_read = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
      .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = tx->image, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, LEVELS, 0, 1 },
      .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
   };
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                        0, 0, NULL, 0, NULL, 1, &to_read);
}

static const char *
pick_spv(int argc, char **argv, const char *suffix, const char *dflt)
{
   for (int i = 1; i < argc; i++) {
      size_t n = strlen(argv[i]), m = strlen(suffix);
      if (n >= m && !strcmp(argv[i] + n - m, suffix))
         return argv[i];
   }
   return dflt;
}

int
main(int argc, char **argv)
{
   const char *e;
   const uint32_t aniso = (e = getenv("TEXAN_N")) ? (uint32_t)atoi(e) : 16u;
   const bool material = (e = getenv("TEXAN_SCENE")) && !strcmp(e, "material");
   const uint32_t W = (e = getenv("TEXAN_SIZE")) ? (uint32_t)atoi(e) : 128u, H = W;
   const bool mip_nearest = (e = getenv("TEXAN_MIP")) && !strcmp(e, "nearest");
   const char *dump = getenv("TEXAN_DUMP");
   const char *vs_path = pick_spv(argc, argv, "tex_aniso_perf.vert.spv", "tex_aniso_perf.vert.spv");
   const char *fs_path = material ? pick_spv(argc, argv, "tex_aniso_mat.frag.spv", "tex_aniso_mat.frag.spv")
                                  : pick_spv(argc, argv, "tex_aniso_perf.frag.spv", "tex_aniso_perf.frag.spv");
   printf("tex_aniso_perf: scene=%s maxAnisotropy=%u %ux%u mip=%s\n", material ? "material" : "plane",
          aniso, W, H, mip_nearest ? "nearest" : "linear");

   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "vortexpipe-tex_aniso_perf",
      .apiVersion = VK_API_VERSION_1_1,
   };
   VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
   VkInstance inst;
   CHECK(vkCreateInstance(&ici, NULL, &inst));
   uint32_t npd = 1;
   VkPhysicalDevice pd;
   CHECK(vkEnumeratePhysicalDevices(inst, &npd, &pd));
   if (npd == 0) { fprintf(stderr, "FAILED: no physical device\n"); return 1; }
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(pd, &props);
   printf("device: %s (maxSamplerAnisotropy %.0f)\n", props.deviceName, props.limits.maxSamplerAnisotropy);
   uint32_t nqf = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, NULL);
   VkQueueFamilyProperties *qfp = calloc(nqf, sizeof(*qfp));
   vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, qfp);
   uint32_t qf = UINT32_MAX;
   for (uint32_t i = 0; i < nqf; i++)
      if (qfp[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) { qf = i; break; }
   free(qfp);
   if (qf == UINT32_MAX) { fprintf(stderr, "FAILED: no graphics queue\n"); return 1; }
   float prio = 1.0f;
   VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = qf,
      .queueCount = 1, .pQueuePriorities = &prio,
   };
   VkPhysicalDeviceFeatures feats = { .samplerAnisotropy = VK_TRUE };
   VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci, .pEnabledFeatures = &feats,
   };
   VkDevice dev;
   CHECK(vkCreateDevice(pd, &dci, NULL, &dev));
   VkQueue queue;
   vkGetDeviceQueue(dev, qf, 0, &queue);
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(pd, &mp);

   /* render target + readback */
   VkImageCreateInfo imci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = FB_FORMAT,
      .extent = { W, H, 1 }, .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   VkImage img;
   CHECK(vkCreateImage(dev, &imci, NULL, &img));
   VkMemoryRequirements imr;
   vkGetImageMemoryRequirements(dev, img, &imr);
   VkMemoryAllocateInfo imai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = imr.size,
      .memoryTypeIndex = find_mem(&mp, imr.memoryTypeBits, 0),
   };
   VkDeviceMemory imem;
   CHECK(vkAllocateMemory(dev, &imai, NULL, &imem));
   CHECK(vkBindImageMemory(dev, img, imem, 0));
   VkImageViewCreateInfo ivci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = img, .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = FB_FORMAT, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
   };
   VkImageView view;
   CHECK(vkCreateImageView(dev, &ivci, NULL, &view));
   VkAttachmentDescription att = {
      .format = FB_FORMAT, .samples = VK_SAMPLE_COUNT_1_BIT, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE, .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
   };
   VkAttachmentReference attref = { .attachment = 0, .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
   VkSubpassDescription sub = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS, .colorAttachmentCount = 1,
      .pColorAttachments = &attref,
   };
   VkRenderPassCreateInfo rpci = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, .attachmentCount = 1, .pAttachments = &att,
      .subpassCount = 1, .pSubpasses = &sub,
   };
   VkRenderPass rp;
   CHECK(vkCreateRenderPass(dev, &rpci, NULL, &rp));
   VkFramebufferCreateInfo fbci = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, .renderPass = rp, .attachmentCount = 1,
      .pAttachments = &view, .width = W, .height = H, .layers = 1,
   };
   VkFramebuffer fb;
   CHECK(vkCreateFramebuffer(dev, &fbci, NULL, &fb));
   const VkDeviceSize rb_bytes = (VkDeviceSize)W * H * 4;
   VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = rb_bytes,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };
   VkBuffer rb;
   CHECK(vkCreateBuffer(dev, &bci, NULL, &rb));
   VkMemoryRequirements bmr;
   vkGetBufferMemoryRequirements(dev, rb, &bmr);
   VkMemoryAllocateInfo bmai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = bmr.size,
      .memoryTypeIndex = find_mem(&mp, bmr.memoryTypeBits,
         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
   };
   VkDeviceMemory bmem;
   CHECK(vkAllocateMemory(dev, &bmai, NULL, &bmem));
   CHECK(vkBindBufferMemory(dev, rb, bmem, 0));

   /* textures + sampler */
   const uint32_t ntex = material ? 2u : 1u;
   struct texture tx[2];
   for (uint32_t i = 0; i < ntex; i++)
      if (make_texture(dev, &mp, &tx[i], i))
         return 1;
   VkSamplerCreateInfo sci = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_LINEAR,
      .minFilter = VK_FILTER_LINEAR,
      .mipmapMode = mip_nearest ? VK_SAMPLER_MIPMAP_MODE_NEAREST : VK_SAMPLER_MIPMAP_MODE_LINEAR,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT, .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT, .anisotropyEnable = aniso > 1,
      .maxAnisotropy = (float)(aniso ? aniso : 1u), .maxLod = (float)LEVELS,
   };
   VkSampler sampler;
   CHECK(vkCreateSampler(dev, &sci, NULL, &sampler));

   /* pipeline */
   VkShaderModule vs = load_module(dev, vs_path), fs = load_module(dev, fs_path);
   if (!vs || !fs) return 1;
   VkDescriptorSetLayoutBinding dslb[2] = {
      { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
      { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT },
   };
   VkDescriptorSetLayoutCreateInfo dslci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = ntex, .pBindings = dslb,
   };
   VkDescriptorSetLayout dsl;
   CHECK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl));
   VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dsl,
   };
   VkPipelineLayout pl;
   CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &pl));
   VkPipelineShaderStageCreateInfo stages[2] = {
      { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT,
        .module = vs, .pName = "main" },
      { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
        .module = fs, .pName = "main" },
   };
   VkPipelineVertexInputStateCreateInfo vi = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
   VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   VkViewport vp = { 0, 0, (float)W, (float)H, 0.0f, 1.0f };
   VkRect2D sc = { { 0, 0 }, { W, H } };
   VkPipelineViewportStateCreateInfo vps = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1,
      .pViewports = &vp, .scissorCount = 1, .pScissors = &sc,
   };
   VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE,
      .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f,
   };
   VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   VkPipelineColorBlendAttachmentState cba = {
      .blendEnable = VK_FALSE, .colorWriteMask = 0xf,
   };
   VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1,
      .pAttachments = &cba,
   };
   VkGraphicsPipelineCreateInfo gpci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .stageCount = 2, .pStages = stages,
      .pVertexInputState = &vi, .pInputAssemblyState = &ia, .pViewportState = &vps,
      .pRasterizationState = &rs, .pMultisampleState = &ms, .pColorBlendState = &cb,
      .layout = pl, .renderPass = rp, .subpass = 0,
   };
   VkPipeline pipe;
   CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipe));

   VkDescriptorPoolSize dps = { .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 2 };
   VkDescriptorPoolCreateInfo dpci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1,
      .pPoolSizes = &dps,
   };
   VkDescriptorPool dpool;
   CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dpool));
   VkDescriptorSetAllocateInfo dsai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dpool,
      .descriptorSetCount = 1, .pSetLayouts = &dsl,
   };
   VkDescriptorSet dset;
   CHECK(vkAllocateDescriptorSets(dev, &dsai, &dset));
   VkDescriptorImageInfo dii[2];
   VkWriteDescriptorSet wds[2];
   for (uint32_t i = 0; i < ntex; i++) {
      dii[i] = (VkDescriptorImageInfo){ .sampler = sampler, .imageView = tx[i].view,
                                        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
      wds[i] = (VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dset, .dstBinding = i,
         .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .pImageInfo = &dii[i],
      };
   }
   vkUpdateDescriptorSets(dev, ntex, wds, 0, NULL);

   VkCommandPoolCreateInfo cmpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = qf,
   };
   VkCommandPool cp;
   CHECK(vkCreateCommandPool(dev, &cmpci, NULL, &cp));
   VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cp,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1,
   };
   VkCommandBuffer cmd;
   CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));
   VkCommandBufferBeginInfo cbbi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   CHECK(vkBeginCommandBuffer(cmd, &cbbi));
   for (uint32_t i = 0; i < ntex; i++)
      upload_texture(cmd, &tx[i]);
   VkClearValue clear = { .color = { .float32 = { 0.25f, 0.4f, 0.7f, 1.0f } } };
   VkRenderPassBeginInfo rpbi = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, .renderPass = rp, .framebuffer = fb,
      .renderArea = { { 0, 0 }, { W, H } }, .clearValueCount = 1, .pClearValues = &clear,
   };
   vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &dset, 0, NULL);
   /* TEXAN_DRAWS repeats the identical draw (no blending, so the image is the
    * same): the difference of two runs isolates one draw's device cycles from
    * the run's fixed work (upload, clear, readback). */
   const uint32_t draws = (e = getenv("TEXAN_DRAWS")) ? (uint32_t)atoi(e) : 1u;
   for (uint32_t d = 0; d < draws; d++)
      vkCmdDraw(cmd, 6, 1, 0, 0);
   vkCmdEndRenderPass(cmd);
   VkBufferImageCopy region = {
      .imageSubresource = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .layerCount = 1 },
      .imageExtent = { W, H, 1 },
   };
   vkCmdCopyImageToBuffer(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &region);
   CHECK(vkEndCommandBuffer(cmd));
   VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd,
   };
   CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
   CHECK(vkQueueWaitIdle(queue));

   uint8_t *px;
   CHECK(vkMapMemory(dev, bmem, 0, rb_bytes, 0, (void **)&px));
   uint64_t sum = 0;
   uint32_t h = 2166136261u;
   for (VkDeviceSize i = 0; i < rb_bytes; i++) {
      sum += px[i];
      h = (h ^ px[i]) * 16777619u;
   }
   if (dump) {
      FILE *f = fopen(dump, "wb");
      if (!f || fwrite(px, 1, rb_bytes, f) != rb_bytes) {
         fprintf(stderr, "FAILED: cannot write %s\n", dump);
         return 1;
      }
      fclose(f);
   }
   /* The plane covers the lower part of the frame; the sky is the clear colour. A
    * frame with no textured pixel at all failed to draw. */
   uint32_t ground = 0;
   for (uint32_t i = 0; i < W * H; i++) {
      const uint8_t *p = px + (size_t)i * 4;
      ground += !(p[0] == 64 && p[1] == 102 && (p[2] == 178 || p[2] == 179));
   }
   vkUnmapMemory(dev, bmem);
   printf("image: fnv=%08x sum=%llu ground=%u/%u\n", h, (unsigned long long)sum, ground, W * H);
   /* Tear the device down so the driver closes its screen: vortexpipe dumps the
    * device's performance counters there (VORTEX_PROFILING). */
   vkDestroyPipeline(dev, pipe, NULL);
   vkDestroyDescriptorPool(dev, dpool, NULL);
   vkDestroyCommandPool(dev, cp, NULL);
   vkDestroySampler(dev, sampler, NULL);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(inst, NULL);
   if (ground < W * H / 4) {
      printf("FAILED (the plane did not draw)\n");
      return 1;
   }
   printf("PASSED (perf workload: the plane drew; no pixel oracle)\n");
   return 0;
}
