/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * vkCmdBlitImage between two sRGB images of one format, mirrored in x and y,
 * NEAREST: every destination texel is one source texel, decoded to linear and
 * encoded back to sRGB, so each must come back with its stored bytes.
 *
 * The source holds every 8-bit code in every channel. A blit that takes the
 * linear value through an 8-bit unorm intermediate before encoding (linear
 * code k, then the sRGB code of k/255) cannot reproduce most of the dark codes:
 * sRGB 1..12 all decode below 0.5/255 and come back as 0, 13..17 as 13, and so
 * on -- 73 of the 256 codes are unreachable that way. That is what the PowerVR
 * SDK's screenshot path (a y-flipping NEAREST blit of the sRGB swapchain image)
 * exposed.
 *
 * The mirror keeps the blit off the copy path (a same-size, unmirrored blit of
 * one format is a plain copy). Both an RGBA and a BGRA sRGB format are covered;
 * alpha is linear and must survive as well.
 *
 * Run against lavapipe with GALLIUM_DRIVER=vortexpipe.
 */

#include <vulkan/vulkan.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define W        256u
#define H        4u
#define TEXELS   (W * H)

#define CHECK(x) do {                                              \
   VkResult _r = (x);                                              \
   if (_r != VK_SUCCESS) {                                         \
      fprintf(stderr, "FAILED: %s -> VkResult %d\n", #x, (int)_r); \
      return 1;                                                    \
   }                                                               \
} while (0)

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

/* The stored bytes of source texel (x, y): every code in every channel. */
static void
src_texel(uint32_t x, uint32_t y, uint8_t t[4])
{
   t[0] = (uint8_t)x;
   t[1] = (uint8_t)(255u - x);
   t[2] = (uint8_t)(x * 7u + y * 64u);
   t[3] = (uint8_t)(x + y * 85u);
}

static int
make_image(VkDevice dev, const VkPhysicalDeviceMemoryProperties *mp, VkFormat fmt,
           VkImage *img, VkDeviceMemory *mem)
{
   VkImageCreateInfo imci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D, .format = fmt,
      .extent = { W, H, 1 }, .mipLevels = 1, .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   CHECK(vkCreateImage(dev, &imci, NULL, img));
   VkMemoryRequirements mr;
   vkGetImageMemoryRequirements(dev, *img, &mr);
   uint32_t mt = find_mem(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
   if (mt == UINT32_MAX) mt = find_mem(mp, mr.memoryTypeBits, 0);
   VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size, .memoryTypeIndex = mt,
   };
   CHECK(vkAllocateMemory(dev, &mai, NULL, mem));
   CHECK(vkBindImageMemory(dev, *img, *mem, 0));
   return 0;
}

static void
barrier(VkCommandBuffer cb, VkImage img, VkImageLayout from, VkImageLayout to,
        VkAccessFlags src, VkAccessFlags dst)
{
   VkImageMemoryBarrier b = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
      .srcAccessMask = src, .dstAccessMask = dst,
      .oldLayout = from, .newLayout = to,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = img, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
   };
   vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        0, 0, NULL, 0, NULL, 1, &b);
}

int
main(void)
{
   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "vortexpipe-blit_srgb",
      .apiVersion = VK_API_VERSION_1_1,
   };
   VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app,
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
      if (qfp[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) { qf = i; break; }
   free(qfp);
   if (qf == UINT32_MAX) { fprintf(stderr, "FAILED: no graphics queue\n"); return 1; }
   float prio = 1.0f;
   VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = qf, .queueCount = 1, .pQueuePriorities = &prio,
   };
   VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
   };
   VkDevice dev;
   CHECK(vkCreateDevice(pd, &dci, NULL, &dev));
   VkQueue queue;
   vkGetDeviceQueue(dev, qf, 0, &queue);
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(pd, &mp);

   const VkDeviceSize bytes = (VkDeviceSize)TEXELS * 4u;
   VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = bytes,
      .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };
   VkBuffer stage;
   CHECK(vkCreateBuffer(dev, &bci, NULL, &stage));
   VkMemoryRequirements smr;
   vkGetBufferMemoryRequirements(dev, stage, &smr);
   uint32_t smt = find_mem(&mp, smr.memoryTypeBits,
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   if (smt == UINT32_MAX) { fprintf(stderr, "FAILED: no host memory\n"); return 1; }
   VkMemoryAllocateInfo smai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = smr.size, .memoryTypeIndex = smt,
   };
   VkDeviceMemory smem;
   CHECK(vkAllocateMemory(dev, &smai, NULL, &smem));
   CHECK(vkBindBufferMemory(dev, stage, smem, 0));

   VkCommandPoolCreateInfo cpi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = qf,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
   };
   VkCommandPool cp;
   CHECK(vkCreateCommandPool(dev, &cpi, NULL, &cp));
   VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = cp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1,
   };
   VkCommandBuffer cb;
   CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));

   static const struct { VkFormat fmt; const char *name; bool bgra; } cases[] = {
      { VK_FORMAT_R8G8B8A8_SRGB, "R8G8B8A8_SRGB", false },
      { VK_FORMAT_B8G8R8A8_SRGB, "B8G8R8A8_SRGB", true },
   };
   for (unsigned c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
      VkFormatProperties fp;
      vkGetPhysicalDeviceFormatProperties(pd, cases[c].fmt, &fp);
      const VkFormatFeatureFlags need = VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT;
      if ((fp.optimalTilingFeatures & need) != need) {
         printf("FAILED (%s: no BLIT_SRC|BLIT_DST)\n", cases[c].name);
         return 1;
      }
      VkImage src, dst;
      VkDeviceMemory srcm, dstm;
      if (make_image(dev, &mp, cases[c].fmt, &src, &srcm) ||
          make_image(dev, &mp, cases[c].fmt, &dst, &dstm))
         return 1;

      uint8_t *sp;
      CHECK(vkMapMemory(dev, smem, 0, bytes, 0, (void **)&sp));
      for (uint32_t y = 0; y < H; y++)
         for (uint32_t x = 0; x < W; x++)
            src_texel(x, y, sp + 4u * (y * W + x));   /* the format's own byte order */
      vkUnmapMemory(dev, smem);

      CHECK(vkResetCommandBuffer(cb, 0));
      VkCommandBufferBeginInfo cbbi = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
      };
      CHECK(vkBeginCommandBuffer(cb, &cbbi));
      barrier(cb, src, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
              0, VK_ACCESS_TRANSFER_WRITE_BIT);
      barrier(cb, dst, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
              0, VK_ACCESS_TRANSFER_WRITE_BIT);
      VkBufferImageCopy region = {
         .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
         .imageExtent = { W, H, 1 },
      };
      vkCmdCopyBufferToImage(cb, stage, src, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
      barrier(cb, src, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
              VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
      /* Mirrored in x and y: destination corners swapped. */
      VkImageBlit blit = {
         .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
         .srcOffsets = { { 0, 0, 0 }, { (int32_t)W, (int32_t)H, 1 } },
         .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
         .dstOffsets = { { (int32_t)W, (int32_t)H, 0 }, { 0, 0, 1 } },
      };
      vkCmdBlitImage(cb, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_NEAREST);
      barrier(cb, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
              VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
      vkCmdCopyImageToBuffer(cb, dst, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stage, 1, &region);
      CHECK(vkEndCommandBuffer(cb));
      VkSubmitInfo si = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb,
      };
      CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
      CHECK(vkQueueWaitIdle(queue));

      CHECK(vkMapMemory(dev, smem, 0, bytes, 0, (void **)&sp));
      unsigned fails = 0, first = 0;
      uint8_t got[4] = { 0 }, want[4] = { 0 };
      for (uint32_t y = 0; y < H; y++)
         for (uint32_t x = 0; x < W; x++) {
            uint8_t w4[4];
            src_texel(W - 1u - x, H - 1u - y, w4);
            const uint8_t *g4 = sp + 4u * (y * W + x);
            if (memcmp(g4, w4, 4)) {
               if (!fails) {
                  first = y * W + x;
                  memcpy(got, g4, 4);
                  memcpy(want, w4, 4);
               }
               fails++;
            }
         }
      vkUnmapMemory(dev, smem);
      if (fails) {
         printf("FAILED (%s: %u/%u texels changed by the blit; first at (%u,%u): "
                "got %u,%u,%u,%u want %u,%u,%u,%u)\n", cases[c].name, fails, TEXELS,
                first % W, first / W, got[0], got[1], got[2], got[3],
                want[0], want[1], want[2], want[3]);
         return 1;
      }
      vkDestroyImage(dev, src, NULL);
      vkDestroyImage(dev, dst, NULL);
      vkFreeMemory(dev, srcm, NULL);
      vkFreeMemory(dev, dstm, NULL);
   }

   vkDestroyCommandPool(dev, cp, NULL);
   vkDestroyBuffer(dev, stage, NULL);
   vkFreeMemory(dev, smem, NULL);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(inst, NULL);
   printf("PASSED (blit_srgb: mirrored NEAREST sRGB blits keep all %u texels, RGBA and BGRA)\n",
          TEXELS);
   return 0;
}
