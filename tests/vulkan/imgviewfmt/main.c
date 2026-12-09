/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * Storage-image stores through a format qualifier other than the view's.
 *
 * Vulkan requires the view's format and the shader's image type to agree only
 * in numeric type (VUID-vkCmdDispatch-format-07753); an image write encodes the
 * texel to the image's format ("Image Writes"). Quake II RTX writes its
 * R16_SFLOAT view depth through an r32f declaration; a driver that sizes the
 * texel by the declaration writes 4-byte words into the 2-byte image and past
 * its end.
 *
 * Three images share one allocation, packed in order: a (80x60 R16_SFLOAT,
 * written through r32f), c (80x60 R8G8B8A8_UNORM, written through rgba16f)
 * and a 320x4 RGBA16F guard cleared to 0.75. Every texel of a and c is stored
 * once; a must read back 0.5 as a half, c the 8-bit codes of (0.5, 0.25, 1, 0),
 * and the guard must keep its clear value.
 *
 * Run against lavapipe with GALLIUM_DRIVER=vortexpipe.
 */

#include <vulkan/vulkan.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NIMG 3

struct img {
   const char *name;
   VkFormat    fmt;
   uint32_t    w, h, bpp;
   uint8_t     expect[8];    /* every texel's bytes afterwards */
   float       clear;
};

static const struct img IMGS[NIMG] = {
   { "a (R16_SFLOAT view, r32f stores)",   VK_FORMAT_R16_SFLOAT,          80, 60, 2,
     { 0x00, 0x38 }, 0.0f },
   { "c (R8G8B8A8_UNORM view, rgba16f stores)", VK_FORMAT_R8G8B8A8_UNORM, 80, 60, 4,
     { 0x80, 0x40, 0xff, 0x00 }, 0.0f },
   { "guard",                              VK_FORMAT_R16G16B16A16_SFLOAT, 320, 4, 8,
     { 0x00, 0x3a, 0x00, 0x3a, 0x00, 0x3a, 0x00, 0x3a }, 0.75f },
};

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

static VkDeviceSize
align_up(VkDeviceSize v, VkDeviceSize a)
{
   return (v + a - 1) / a * a;
}

int
main(int argc, char **argv)
{
   const char *cs_path = (argc > 1) ? argv[1] : "imgviewfmt.comp.spv";

   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "vortexpipe-imgviewfmt",
      .apiVersion = VK_API_VERSION_1_1,
   };
   VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance inst;
   CHECK(vkCreateInstance(&ici, NULL, &inst));
   uint32_t npd = 1;
   VkPhysicalDevice pd;
   CHECK(vkEnumeratePhysicalDevices(inst, &npd, &pd));
   if (npd == 0) { fprintf(stderr, "FAILED: no physical device\n"); return 1; }
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(pd, &props);
   printf("device: %s\n", props.deviceName);

   uint32_t nqf = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, NULL);
   VkQueueFamilyProperties *qfp = calloc(nqf, sizeof(*qfp));
   vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, qfp);
   uint32_t qf = UINT32_MAX;
   for (uint32_t i = 0; i < nqf; i++)
      if (qfp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
   free(qfp);
   if (qf == UINT32_MAX) { fprintf(stderr, "FAILED: no compute queue\n"); return 1; }
   float prio = 1.0f;
   VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = qf, .queueCount = 1, .pQueuePriorities = &prio,
   };
   VkPhysicalDeviceFeatures have;
   vkGetPhysicalDeviceFeatures(pd, &have);
   /* R16_SFLOAT is an extended storage format. */
   if (!have.shaderStorageImageExtendedFormats) {
      fprintf(stderr, "FAILED: shaderStorageImageExtendedFormats not supported\n");
      return 1;
   }
   VkPhysicalDeviceFeatures want = { .shaderStorageImageExtendedFormats = VK_TRUE };
   VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
      .pEnabledFeatures = &want,
   };
   VkDevice dev;
   CHECK(vkCreateDevice(pd, &dci, NULL, &dev));
   VkQueue queue;
   vkGetDeviceQueue(dev, qf, 0, &queue);
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(pd, &mp);
   const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

   /* The three images, packed back to back in one allocation. */
   VkImage img[NIMG];
   VkImageView view[NIMG];
   VkDeviceSize off[NIMG];
   VkDeviceSize end = 0;
   uint32_t bits = ~0u;
   for (unsigned i = 0; i < NIMG; i++) {
      VkImageCreateInfo imci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .imageType = VK_IMAGE_TYPE_2D, .format = IMGS[i].fmt,
         .extent = { IMGS[i].w, IMGS[i].h, 1 }, .mipLevels = 1, .arrayLayers = 1,
         .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                  VK_IMAGE_USAGE_TRANSFER_DST_BIT,
         .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      };
      CHECK(vkCreateImage(dev, &imci, NULL, &img[i]));
      VkMemoryRequirements mr;
      vkGetImageMemoryRequirements(dev, img[i], &mr);
      off[i] = align_up(end, mr.alignment);
      end = off[i] + mr.size;
      bits &= mr.memoryTypeBits;
      printf("%s: %ux%u at offset %llu, %llu bytes\n", IMGS[i].name, IMGS[i].w, IMGS[i].h,
             (unsigned long long)off[i], (unsigned long long)mr.size);
   }
   VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = end, .memoryTypeIndex = find_mem(&mp, bits, 0),
   };
   if (mai.memoryTypeIndex == UINT32_MAX) {
      fprintf(stderr, "FAILED: no memory type holds all three images\n");
      return 1;
   }
   VkDeviceMemory imem;
   CHECK(vkAllocateMemory(dev, &mai, NULL, &imem));
   for (unsigned i = 0; i < NIMG; i++) {
      CHECK(vkBindImageMemory(dev, img[i], imem, off[i]));
      VkImageViewCreateInfo ivci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .image = img[i], .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = IMGS[i].fmt,
         .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
      };
      CHECK(vkCreateImageView(dev, &ivci, NULL, &view[i]));
   }

   /* One readback buffer, the images' texels tightly packed in order. */
   VkDeviceSize roff[NIMG], rsize = 0;
   for (unsigned i = 0; i < NIMG; i++) {
      roff[i] = rsize;
      rsize += (VkDeviceSize)IMGS[i].w * IMGS[i].h * IMGS[i].bpp;
   }
   VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = rsize, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };
   VkBuffer rb;
   CHECK(vkCreateBuffer(dev, &bci, NULL, &rb));
   VkMemoryRequirements bmr;
   vkGetBufferMemoryRequirements(dev, rb, &bmr);
   VkMemoryAllocateInfo bmai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = bmr.size, .memoryTypeIndex = find_mem(&mp, bmr.memoryTypeBits, host),
   };
   VkDeviceMemory rmem;
   CHECK(vkAllocateMemory(dev, &bmai, NULL, &rmem));
   CHECK(vkBindBufferMemory(dev, rb, rmem, 0));

   size_t sz = 0;
   uint32_t *spv = read_spirv(cs_path, &sz);
   if (!spv) return 1;
   VkShaderModuleCreateInfo smci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sz, .pCode = spv,
   };
   VkShaderModule cs;
   CHECK(vkCreateShaderModule(dev, &smci, NULL, &cs));
   free(spv);
   VkDescriptorSetLayoutBinding b[2];
   for (unsigned i = 0; i < 2; i++) {
      b[i] = (VkDescriptorSetLayoutBinding){
         .binding = i, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      };
   }
   VkDescriptorSetLayoutCreateInfo dslci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 2, .pBindings = b,
   };
   VkDescriptorSetLayout dsl;
   CHECK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl));
   VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1, .pSetLayouts = &dsl,
   };
   VkPipelineLayout pl;
   CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &pl));
   VkComputePipelineCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                 .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = cs, .pName = "main" },
      .layout = pl,
   };
   VkPipeline pipe;
   CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe));
   VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2 };
   VkDescriptorPoolCreateInfo dpci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &dps,
   };
   VkDescriptorPool dpool;
   CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dpool));
   VkDescriptorSetAllocateInfo dsai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = dpool, .descriptorSetCount = 1, .pSetLayouts = &dsl,
   };
   VkDescriptorSet dset;
   CHECK(vkAllocateDescriptorSets(dev, &dsai, &dset));
   VkDescriptorImageInfo dii[2];
   VkWriteDescriptorSet wds[2];
   for (unsigned i = 0; i < 2; i++) {
      dii[i] = (VkDescriptorImageInfo){ .imageView = view[i], .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
      wds[i] = (VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dset, .dstBinding = i,
         .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .pImageInfo = &dii[i],
      };
   }
   vkUpdateDescriptorSets(dev, 2, wds, 0, NULL);

   VkCommandPoolCreateInfo cmpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = qf,
   };
   VkCommandPool cp;
   CHECK(vkCreateCommandPool(dev, &cmpci, NULL, &cp));
   VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = cp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1,
   };
   VkCommandBuffer cmd;
   CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));
   VkCommandBufferBeginInfo cbbi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   CHECK(vkBeginCommandBuffer(cmd, &cbbi));
   const VkImageSubresourceRange range = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
   for (unsigned i = 0; i < NIMG; i++) {
      VkImageMemoryBarrier toc = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = img[i],
         .subresourceRange = range, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      };
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &toc);
      VkClearColorValue cv = { .float32 = { IMGS[i].clear, IMGS[i].clear,
                                            IMGS[i].clear, IMGS[i].clear } };
      vkCmdClearColorImage(cmd, img[i], VK_IMAGE_LAYOUT_GENERAL, &cv, 1, &range);
   }
   VkMemoryBarrier mb0 = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
   };
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        0, 1, &mb0, 0, NULL, 0, NULL);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dset, 0, NULL);
   vkCmdDispatch(cmd, 20, 15, 1);   /* 80x60 invocations, 4x4 per group */
   VkMemoryBarrier mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
   };
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        0, 1, &mb, 0, NULL, 0, NULL);
   for (unsigned i = 0; i < NIMG; i++) {
      VkBufferImageCopy region = {
         .bufferOffset = roff[i],
         .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
         .imageExtent = { IMGS[i].w, IMGS[i].h, 1 },
      };
      vkCmdCopyImageToBuffer(cmd, img[i], VK_IMAGE_LAYOUT_GENERAL, rb, 1, &region);
   }
   CHECK(vkEndCommandBuffer(cmd));
   VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd,
   };
   CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
   CHECK(vkQueueWaitIdle(queue));

   uint8_t *v;
   CHECK(vkMapMemory(dev, rmem, 0, VK_WHOLE_SIZE, 0, (void **)&v));
   unsigned failed = 0;
   for (unsigned i = 0; i < NIMG; i++) {
      unsigned bad = 0;
      for (uint32_t y = 0; y < IMGS[i].h; y++) {
         for (uint32_t x = 0; x < IMGS[i].w; x++) {
            const uint8_t *t = v + roff[i] + ((VkDeviceSize)y * IMGS[i].w + x) * IMGS[i].bpp;
            if (memcmp(t, IMGS[i].expect, IMGS[i].bpp)) {
               if (bad < 4) {
                  printf("  %s texel (%u,%u):", IMGS[i].name, x, y);
                  for (unsigned k = 0; k < IMGS[i].bpp; k++)
                     printf(" %02x", t[k]);
                  printf(", expected");
                  for (unsigned k = 0; k < IMGS[i].bpp; k++)
                     printf(" %02x", IMGS[i].expect[k]);
                  printf("\n");
               }
               bad++;
            }
         }
      }
      printf("%s: %s", IMGS[i].name, bad ? "FAIL" : "pass");
      if (bad) printf(" (%u texel(s) overwritten)", bad);
      printf("\n");
      if (bad) failed++;
   }
   vkUnmapMemory(dev, rmem);
   if (failed) {
      printf("FAILED (%u image(s))\n", failed);
      return 1;
   }
   printf("PASSED (storage-image stores encode the view's format)\n");
   return 0;
}
