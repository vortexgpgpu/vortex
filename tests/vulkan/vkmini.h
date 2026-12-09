/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * Minimal shared boilerplate for the small single-pass Vulkan tests (quadderiv,
 * fsout_unbound, devcaps, cullmatrix, perspinterp, unorm_round): instance and
 * device bring-up, images with their memory, one render pass + pipeline + draw,
 * and readback. Every test that includes it keeps its own checking; this file
 * only removes the ~300 lines of setup each would otherwise repeat.
 *
 * Header-only (static inline functions, so a test may use any subset); a test
 * includes it as "../vkmini.h".
 */
#ifndef VKMINI_H
#define VKMINI_H

#include <vulkan/vulkan.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define VKM_CHECK(x) do {                                          \
   VkResult _r = (x);                                              \
   if (_r != VK_SUCCESS) {                                         \
      fprintf(stderr, "FAILED: %s -> VkResult %d\n", #x, (int)_r); \
      return -1;                                                   \
   }                                                               \
} while (0)

typedef struct {
   VkInstance inst;
   VkPhysicalDevice pd;
   VkDevice dev;
   VkQueue q;
   uint32_t qf;
   VkPhysicalDeviceMemoryProperties mp;
   VkCommandPool cp;
   char name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
} vkm_t;

typedef struct {
   VkImage img;
   VkDeviceMemory mem;
   VkImageView view;
   VkFormat fmt;
   VkImageAspectFlags aspect;
   uint32_t w, h, levels;
} vkm_image_t;

/* Instance only; returns the number of physical devices it exposes (or -1). */
static inline int
vkm_instance(vkm_t *m, const char *app_name)
{
   memset(m, 0, sizeof *m);
   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = app_name,
      .apiVersion = VK_API_VERSION_1_1,
   };
   VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   if (vkCreateInstance(&ici, NULL, &m->inst) != VK_SUCCESS) {
      m->inst = VK_NULL_HANDLE;
      fprintf(stderr, "FAILED: vkCreateInstance\n");
      return -1;
   }
   uint32_t npd = 0;
   VkResult r = vkEnumeratePhysicalDevices(m->inst, &npd, NULL);
   if (r != VK_SUCCESS) {
      /* not "FAILED:": a caller may expect no device (tests/vulkan/devcaps) */
      fprintf(stderr, "vkEnumeratePhysicalDevices -> VkResult %d\n", (int)r);
      return -1;
   }
   return (int)npd;
}

/* Device 0 with one graphics queue and a command pool; prints "device: <name>". */
static inline int
vkm_device(vkm_t *m)
{
   uint32_t npd = 1;
   if (vkEnumeratePhysicalDevices(m->inst, &npd, &m->pd) < 0 || npd == 0) {
      fprintf(stderr, "FAILED: no physical device\n");
      return -1;
   }
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(m->pd, &props);
   memcpy(m->name, props.deviceName, sizeof m->name);
   printf("device: %s\n", m->name);
   uint32_t nqf = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(m->pd, &nqf, NULL);
   VkQueueFamilyProperties qfp[16];
   if (nqf > 16) nqf = 16;
   vkGetPhysicalDeviceQueueFamilyProperties(m->pd, &nqf, qfp);
   m->qf = UINT32_MAX;
   for (uint32_t i = 0; i < nqf; i++) {
      if (qfp[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) { m->qf = i; break; }
   }
   if (m->qf == UINT32_MAX) { fprintf(stderr, "FAILED: no graphics queue\n"); return -1; }
   float prio = 1.0f;
   VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = m->qf, .queueCount = 1, .pQueuePriorities = &prio,
   };
   VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
   };
   VKM_CHECK(vkCreateDevice(m->pd, &dci, NULL, &m->dev));
   vkGetDeviceQueue(m->dev, m->qf, 0, &m->q);
   vkGetPhysicalDeviceMemoryProperties(m->pd, &m->mp);
   VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = m->qf,
   };
   VKM_CHECK(vkCreateCommandPool(m->dev, &cpci, NULL, &m->cp));
   return 0;
}

static inline int
vkm_init(vkm_t *m, const char *app_name)
{
   int n = vkm_instance(m, app_name);
   if (n <= 0) {
      if (n == 0) fprintf(stderr, "FAILED: no physical device\n");
      return -1;
   }
   return vkm_device(m);
}

static inline void
vkm_fini(vkm_t *m)
{
   if (m->dev) {
      vkDeviceWaitIdle(m->dev);
      vkDestroyCommandPool(m->dev, m->cp, NULL);
      vkDestroyDevice(m->dev, NULL);
   }
   if (m->inst) vkDestroyInstance(m->inst, NULL);
}

static inline uint32_t
vkm_find_mem(const vkm_t *m, uint32_t bits, VkMemoryPropertyFlags want)
{
   for (uint32_t i = 0; i < m->mp.memoryTypeCount; i++) {
      if ((bits & (1u << i)) && (m->mp.memoryTypes[i].propertyFlags & want) == want)
         return i;
   }
   return UINT32_MAX;
}

static inline VkShaderModule
vkm_module(vkm_t *m, const char *path)
{
   FILE *f = fopen(path, "rb");
   if (!f) { fprintf(stderr, "FAILED: cannot open %s\n", path); return VK_NULL_HANDLE; }
   fseek(f, 0, SEEK_END);
   long sz = ftell(f);
   fseek(f, 0, SEEK_SET);
   uint32_t *buf = malloc((size_t)sz);
   if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
      fclose(f); free(buf);
      fprintf(stderr, "FAILED: cannot read %s\n", path);
      return VK_NULL_HANDLE;
   }
   fclose(f);
   VkShaderModuleCreateInfo smci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = (size_t)sz, .pCode = buf,
   };
   VkShaderModule sm = VK_NULL_HANDLE;
   if (vkCreateShaderModule(m->dev, &smci, NULL, &sm) != VK_SUCCESS)
      sm = VK_NULL_HANDLE;
   free(buf);
   return sm;
}

static inline int
vkm_image(vkm_t *m, vkm_image_t *im, VkFormat fmt, uint32_t w, uint32_t h,
          uint32_t levels, VkImageUsageFlags usage, VkImageAspectFlags aspect)
{
   memset(im, 0, sizeof *im);
   im->fmt = fmt; im->w = w; im->h = h; im->levels = levels; im->aspect = aspect;
   VkImageCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D, .format = fmt,
      .extent = { w, h, 1 }, .mipLevels = levels, .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usage, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   VKM_CHECK(vkCreateImage(m->dev, &ci, NULL, &im->img));
   VkMemoryRequirements mr;
   vkGetImageMemoryRequirements(m->dev, im->img, &mr);
   uint32_t mt = vkm_find_mem(m, mr.memoryTypeBits, 0);
   if (mt == UINT32_MAX) { fprintf(stderr, "FAILED: no image memory\n"); return -1; }
   VkMemoryAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size, .memoryTypeIndex = mt,
   };
   VKM_CHECK(vkAllocateMemory(m->dev, &ai, NULL, &im->mem));
   VKM_CHECK(vkBindImageMemory(m->dev, im->img, im->mem, 0));
   VkImageViewCreateInfo vci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = im->img, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = fmt,
      .subresourceRange = { .aspectMask = aspect, .levelCount = levels, .layerCount = 1 },
   };
   VKM_CHECK(vkCreateImageView(m->dev, &vci, NULL, &im->view));
   return 0;
}

static inline void
vkm_image_free(vkm_t *m, vkm_image_t *im)
{
   if (!im->img) return;
   vkDestroyImageView(m->dev, im->view, NULL);
   vkDestroyImage(m->dev, im->img, NULL);
   vkFreeMemory(m->dev, im->mem, NULL);
   memset(im, 0, sizeof *im);
}

static inline int
vkm_begin(vkm_t *m, VkCommandBuffer *cmd)
{
   VkCommandBufferAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = m->cp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VKM_CHECK(vkAllocateCommandBuffers(m->dev, &ai, cmd));
   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   VKM_CHECK(vkBeginCommandBuffer(*cmd, &bi));
   return 0;
}

static inline int
vkm_submit(vkm_t *m, VkCommandBuffer cmd)
{
   VKM_CHECK(vkEndCommandBuffer(cmd));
   VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1, .pCommandBuffers = &cmd,
   };
   VKM_CHECK(vkQueueSubmit(m->q, 1, &si, VK_NULL_HANDLE));
   VKM_CHECK(vkQueueWaitIdle(m->q));
   vkFreeCommandBuffers(m->dev, m->cp, 1, &cmd);
   return 0;
}

static inline void
vkm_barrier(VkCommandBuffer cmd, const vkm_image_t *im, VkImageLayout from,
            VkImageLayout to)
{
   VkImageMemoryBarrier b = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
      .oldLayout = from, .newLayout = to,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = im->img,
      .subresourceRange = { .aspectMask = im->aspect, .levelCount = im->levels,
                            .layerCount = 1 },
   };
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0, NULL,
                        1, &b);
}

/* A host-visible buffer of `bytes`, mapped. */
static inline int
vkm_hostbuf(vkm_t *m, VkDeviceSize bytes, VkBufferUsageFlags usage, VkBuffer *buf,
            VkDeviceMemory *mem, void **map)
{
   VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = bytes, .usage = usage,
   };
   VKM_CHECK(vkCreateBuffer(m->dev, &bci, NULL, buf));
   VkMemoryRequirements mr;
   vkGetBufferMemoryRequirements(m->dev, *buf, &mr);
   uint32_t mt = vkm_find_mem(m, mr.memoryTypeBits,
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   if (mt == UINT32_MAX) { fprintf(stderr, "FAILED: no host memory\n"); return -1; }
   VkMemoryAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size, .memoryTypeIndex = mt,
   };
   VKM_CHECK(vkAllocateMemory(m->dev, &ai, NULL, mem));
   VKM_CHECK(vkBindBufferMemory(m->dev, *buf, *mem, 0));
   VKM_CHECK(vkMapMemory(m->dev, *mem, 0, bytes, 0, map));
   return 0;
}

/* Level 0 of an image in TRANSFER_SRC_OPTIMAL layout -> out (w*h*bpp bytes). */
static inline int
vkm_read(vkm_t *m, const vkm_image_t *im, uint32_t bpp, void *out)
{
   const VkDeviceSize bytes = (VkDeviceSize)im->w * im->h * bpp;
   VkBuffer buf; VkDeviceMemory mem; void *map;
   if (vkm_hostbuf(m, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &buf, &mem, &map))
      return -1;
   VkCommandBuffer cmd;
   if (vkm_begin(m, &cmd)) return -1;
   VkBufferImageCopy r = {
      .imageSubresource = { .aspectMask = im->aspect, .layerCount = 1 },
      .imageExtent = { im->w, im->h, 1 },
   };
   vkCmdCopyImageToBuffer(cmd, im->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buf, 1, &r);
   if (vkm_submit(m, cmd)) return -1;
   memcpy(out, map, (size_t)bytes);
   vkUnmapMemory(m->dev, mem);
   vkDestroyBuffer(m->dev, buf, NULL);
   vkFreeMemory(m->dev, mem, NULL);
   return 0;
}

/* Every mip level of a colour image cleared to its own value, left in
 * SHADER_READ_ONLY_OPTIMAL for sampling. */
static inline int
vkm_clear_levels(vkm_t *m, const vkm_image_t *im, const VkClearColorValue *vals)
{
   VkCommandBuffer cmd;
   if (vkm_begin(m, &cmd)) return -1;
   vkm_barrier(cmd, im, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
   for (uint32_t l = 0; l < im->levels; l++) {
      VkImageSubresourceRange r = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                                    .baseMipLevel = l, .levelCount = 1, .layerCount = 1 };
      vkCmdClearColorImage(cmd, im->img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &vals[l], 1, &r);
   }
   vkm_barrier(cmd, im, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
   return vkm_submit(m, cmd);
}

/* Level 0 of a single-level image uploaded from host data, left in
 * SHADER_READ_ONLY_OPTIMAL. */
static inline int
vkm_upload(vkm_t *m, const vkm_image_t *im, const void *data, uint32_t bpp)
{
   const VkDeviceSize bytes = (VkDeviceSize)im->w * im->h * bpp;
   VkBuffer buf; VkDeviceMemory mem; void *map;
   if (vkm_hostbuf(m, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &buf, &mem, &map))
      return -1;
   memcpy(map, data, (size_t)bytes);
   VkCommandBuffer cmd;
   if (vkm_begin(m, &cmd)) return -1;
   vkm_barrier(cmd, im, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
   VkBufferImageCopy r = {
      .imageSubresource = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .layerCount = 1 },
      .imageExtent = { im->w, im->h, 1 },
   };
   vkCmdCopyBufferToImage(cmd, buf, im->img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
   vkm_barrier(cmd, im, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
   if (vkm_submit(m, cmd)) return -1;
   vkUnmapMemory(m->dev, mem);
   vkDestroyBuffer(m->dev, buf, NULL);
   vkFreeMemory(m->dev, mem, NULL);
   return 0;
}

static inline int
vkm_sampler(vkm_t *m, VkFilter filter, VkSamplerMipmapMode mip, VkSampler *s)
{
   VkSamplerCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = filter, .minFilter = filter, .mipmapMode = mip,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .minLod = 0.0f, .maxLod = 16.0f,
   };
   VKM_CHECK(vkCreateSampler(m->dev, &ci, NULL, s));
   return 0;
}

/* One render pass, one pipeline, one draw of `vertex_count` vertices without
 * vertex buffers. Every attachment is cleared, and left in TRANSFER_SRC_OPTIMAL
 * for vkm_read. `push` (if any) is visible to both stages; `tex_view` (if any)
 * is a combined image sampler at set 0 binding 0 of the fragment stage. */
typedef struct {
   VkShaderModule vs, fs;
   uint32_t ncolor;
   vkm_image_t *color[8];
   VkColorComponentFlags colormask[8];     /* 0 = all four channels */
   vkm_image_t *depth;
   bool depth_test, depth_write;
   bool depth_lequal;                      /* LESS_OR_EQUAL instead of LESS */
   bool depth_load;                        /* keep the depth a previous vkm_draw left */
   VkCullModeFlags cull;
   VkFrontFace front;
   VkViewport viewport;                    /* .width == 0: the full target */
   const void *push;
   uint32_t push_size;
   VkImageView tex_view;
   VkSampler sampler;
   uint32_t vertex_count;
   VkClearColorValue clear;
   float clear_depth;
} vkm_draw_t;

static inline int
vkm_draw(vkm_t *m, const vkm_draw_t *d)
{
   /* A NULL colour entry is an unused attachment slot (VK_ATTACHMENT_UNUSED). */
   const vkm_image_t *any = d->depth;
   for (uint32_t i = 0; i < d->ncolor; i++)
      if (d->color[i]) { any = d->color[i]; break; }
   const uint32_t W = any->w, H = any->h;
   VkAttachmentDescription att[9];
   VkAttachmentReference cref[8], dref;
   VkImageView views[9];
   uint32_t na = 0;
   for (uint32_t i = 0; i < d->ncolor; i++) {
      if (!d->color[i]) {
         cref[i] = (VkAttachmentReference){ VK_ATTACHMENT_UNUSED,
                                            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
         continue;
      }
      att[na] = (VkAttachmentDescription){
         .format = d->color[i]->fmt, .samples = VK_SAMPLE_COUNT_1_BIT,
         .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
         .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
         .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      };
      cref[i] = (VkAttachmentReference){ na, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
      views[na++] = d->color[i]->view;
   }
   if (d->depth) {
      att[na] = (VkAttachmentDescription){
         .format = d->depth->fmt, .samples = VK_SAMPLE_COUNT_1_BIT,
         .loadOp = d->depth_load ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
         .initialLayout = d->depth_load ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
                                        : VK_IMAGE_LAYOUT_UNDEFINED,
         .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      };
      dref = (VkAttachmentReference){ na, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
      views[na++] = d->depth->view;
   }
   VkSubpassDescription sub = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = d->ncolor, .pColorAttachments = cref,
      .pDepthStencilAttachment = d->depth ? &dref : NULL,
   };
   VkRenderPassCreateInfo rpci = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = na, .pAttachments = att,
      .subpassCount = 1, .pSubpasses = &sub,
   };
   VkRenderPass rp;
   VKM_CHECK(vkCreateRenderPass(m->dev, &rpci, NULL, &rp));
   VkFramebufferCreateInfo fbci = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = rp, .attachmentCount = na, .pAttachments = views,
      .width = W, .height = H, .layers = 1,
   };
   VkFramebuffer fb;
   VKM_CHECK(vkCreateFramebuffer(m->dev, &fbci, NULL, &fb));

   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   VkDescriptorPool dp = VK_NULL_HANDLE;
   VkDescriptorSet ds = VK_NULL_HANDLE;
   if (d->tex_view) {
      VkDescriptorSetLayoutBinding b = {
         .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
      };
      VkDescriptorSetLayoutCreateInfo lci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 1, .pBindings = &b,
      };
      VKM_CHECK(vkCreateDescriptorSetLayout(m->dev, &lci, NULL, &dsl));
      VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1 };
      VkDescriptorPoolCreateInfo pci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps,
      };
      VKM_CHECK(vkCreateDescriptorPool(m->dev, &pci, NULL, &dp));
      VkDescriptorSetAllocateInfo sai = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl,
      };
      VKM_CHECK(vkAllocateDescriptorSets(m->dev, &sai, &ds));
      VkDescriptorImageInfo ii = { d->sampler, d->tex_view,
                                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
      VkWriteDescriptorSet w = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = ds, .dstBinding = 0, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii,
      };
      vkUpdateDescriptorSets(m->dev, 1, &w, 0, NULL);
   }
   VkPushConstantRange pcr = {
      VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, d->push_size,
   };
   VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = dsl ? 1u : 0u, .pSetLayouts = &dsl,
      .pushConstantRangeCount = d->push_size ? 1u : 0u, .pPushConstantRanges = &pcr,
   };
   VkPipelineLayout pl;
   VKM_CHECK(vkCreatePipelineLayout(m->dev, &plci, NULL, &pl));

   VkPipelineShaderStageCreateInfo stages[2] = {
      { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = d->vs, .pName = "main" },
      { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = d->fs, .pName = "main" },
   };
   VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   VkViewport vp = d->viewport;
   if (vp.width == 0.0f)
      vp = (VkViewport){ 0, 0, (float)W, (float)H, 0.0f, 1.0f };
   VkRect2D sc = { { 0, 0 }, { W, H } };
   VkPipelineViewportStateCreateInfo vps = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1, .pViewports = &vp, .scissorCount = 1, .pScissors = &sc,
   };
   VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = d->cull,
      .frontFace = d->front, .lineWidth = 1.0f,
   };
   VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   VkPipelineDepthStencilStateCreateInfo dss = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = d->depth_test, .depthWriteEnable = d->depth_write,
      .depthCompareOp = d->depth_lequal ? VK_COMPARE_OP_LESS_OR_EQUAL : VK_COMPARE_OP_LESS,
   };
   VkPipelineColorBlendAttachmentState cba[8];
   for (uint32_t i = 0; i < d->ncolor; i++) {
      cba[i] = (VkPipelineColorBlendAttachmentState){
         .blendEnable = VK_FALSE,
         .colorWriteMask = d->colormask[i] ? d->colormask[i]
                         : (VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                            VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT),
      };
   }
   VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = d->ncolor, .pAttachments = cba,
   };
   VkGraphicsPipelineCreateInfo gpci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .stageCount = 2, .pStages = stages,
      .pVertexInputState = &vi, .pInputAssemblyState = &ia,
      .pViewportState = &vps, .pRasterizationState = &rs,
      .pMultisampleState = &ms, .pDepthStencilState = d->depth ? &dss : NULL,
      .pColorBlendState = &cb, .layout = pl, .renderPass = rp, .subpass = 0,
   };
   VkPipeline pipe;
   VKM_CHECK(vkCreateGraphicsPipelines(m->dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipe));

   VkCommandBuffer cmd;
   if (vkm_begin(m, &cmd)) return -1;
   VkClearValue clears[9];
   for (uint32_t i = 0; i < na; i++)
      clears[i].color = d->clear;
   if (d->depth)
      clears[na - 1].depthStencil = (VkClearDepthStencilValue){ d->clear_depth, 0 };
   VkRenderPassBeginInfo rpbi = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = rp, .framebuffer = fb, .renderArea = { { 0, 0 }, { W, H } },
      .clearValueCount = na, .pClearValues = clears,
   };
   vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   if (ds)
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &ds, 0, NULL);
   if (d->push_size)
      vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                         0, d->push_size, d->push);
   vkCmdDraw(cmd, d->vertex_count, 1, 0, 0);
   vkCmdEndRenderPass(cmd);
   if (vkm_submit(m, cmd)) return -1;

   vkDestroyPipeline(m->dev, pipe, NULL);
   vkDestroyPipelineLayout(m->dev, pl, NULL);
   if (dp) vkDestroyDescriptorPool(m->dev, dp, NULL);
   if (dsl) vkDestroyDescriptorSetLayout(m->dev, dsl, NULL);
   vkDestroyFramebuffer(m->dev, fb, NULL);
   vkDestroyRenderPass(m->dev, rp, NULL);
   return 0;
}

#endif /* VKMINI_H */
