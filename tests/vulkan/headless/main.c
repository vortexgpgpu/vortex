/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * Headless presentation test for the vortexpipe driver.
 *
 * A windowless application (Vulkan-Samples --headless-surface, Sascha Willems'
 * examples built with USE_HEADLESS) renders to a swapchain on a
 * VK_EXT_headless_surface. This creates one, a 16x16 RGBA8 swapchain on it,
 * and for three frames acquires an image, clears it on the device to the
 * frame's colour, copies it to a host buffer and presents it, checking every
 * pixel. It then acquires an image and gives it back unpresented with
 * vkReleaseSwapchainImagesEXT (VK_EXT_swapchain_maintenance1) when the device
 * offers that, and acquires again.
 */

#include <vulkan/vulkan.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SIZE 16u

#define CHECK(x) do {                                              \
   VkResult _r = (x);                                              \
   if (_r != VK_SUCCESS) {                                         \
      fprintf(stderr, "FAILED: %s -> VkResult %d\n", #x, (int)_r); \
      return false;                                                \
   }                                                               \
} while (0)

static bool
has_ext(const VkExtensionProperties *e, uint32_t n, const char *name)
{
   for (uint32_t i = 0; i < n; i++)
      if (!strcmp(e[i].extensionName, name))
         return true;
   return false;
}

static uint32_t
find_mem(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits, VkMemoryPropertyFlags want)
{
   for (uint32_t i = 0; i < mp->memoryTypeCount; i++)
      if ((bits & (1u << i)) && (mp->memoryTypes[i].propertyFlags & want) == want)
         return i;
   return UINT32_MAX;
}

static bool
run(void)
{
   const char *inst_exts[] = { VK_KHR_SURFACE_EXTENSION_NAME, VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME };
   VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
                             .apiVersion = VK_API_VERSION_1_1 };
   VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                                .pApplicationInfo = &app,
                                .enabledExtensionCount = 2, .ppEnabledExtensionNames = inst_exts };
   VkInstance inst;
   CHECK(vkCreateInstance(&ici, NULL, &inst));

   uint32_t npd = 1;
   VkPhysicalDevice pd;
   VkResult r = vkEnumeratePhysicalDevices(inst, &npd, &pd);
   if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || npd == 0) {
      fprintf(stderr, "FAILED: no physical device\n");
      return false;
   }

   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(pd, &props);
   printf("device: %s\n", props.deviceName);

   PFN_vkCreateHeadlessSurfaceEXT create_surface =
      (PFN_vkCreateHeadlessSurfaceEXT)vkGetInstanceProcAddr(inst, "vkCreateHeadlessSurfaceEXT");
   if (!create_surface) {
      fprintf(stderr, "FAILED: no vkCreateHeadlessSurfaceEXT\n");
      return false;
   }
   VkHeadlessSurfaceCreateInfoEXT hci = { .sType = VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT };
   VkSurfaceKHR surface;
   CHECK(create_surface(inst, &hci, NULL, &surface));

   VkBool32 present_ok = VK_FALSE;
   CHECK(vkGetPhysicalDeviceSurfaceSupportKHR(pd, 0, surface, &present_ok));
   if (!present_ok) {
      fprintf(stderr, "FAILED: queue family 0 cannot present to the surface\n");
      return false;
   }
   VkSurfaceCapabilitiesKHR caps;
   CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(pd, surface, &caps));
   const VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
   if ((caps.supportedUsageFlags & usage) != usage) {
      fprintf(stderr, "FAILED: surface usage 0x%x lacks transfer src/dst\n", caps.supportedUsageFlags);
      return false;
   }

   uint32_t ndext = 0;
   CHECK(vkEnumerateDeviceExtensionProperties(pd, NULL, &ndext, NULL));
   VkExtensionProperties *dext = calloc(ndext, sizeof(*dext));
   CHECK(vkEnumerateDeviceExtensionProperties(pd, NULL, &ndext, dext));
   const bool maint1 = has_ext(dext, ndext, VK_EXT_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME);
   free(dext);

   const char *dev_exts[] = { VK_KHR_SWAPCHAIN_EXTENSION_NAME, VK_EXT_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME };
   VkPhysicalDeviceSwapchainMaintenance1FeaturesEXT m1f = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SWAPCHAIN_MAINTENANCE_1_FEATURES_EXT,
      .swapchainMaintenance1 = VK_TRUE };
   float prio = 1.0f;
   VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                                   .queueFamilyIndex = 0, .queueCount = 1,
                                   .pQueuePriorities = &prio };
   VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                              .pNext = maint1 ? &m1f : NULL,
                              .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
                              .enabledExtensionCount = maint1 ? 2 : 1,
                              .ppEnabledExtensionNames = dev_exts };
   VkDevice dev;
   CHECK(vkCreateDevice(pd, &dci, NULL, &dev));
   VkQueue queue;
   vkGetDeviceQueue(dev, 0, 0, &queue);

   VkSwapchainCreateInfoKHR sci = {
      .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
      .surface = surface,
      .minImageCount = caps.minImageCount > 2 ? caps.minImageCount : 2,
      .imageFormat = VK_FORMAT_R8G8B8A8_UNORM,
      .imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
      .imageExtent = { SIZE, SIZE },
      .imageArrayLayers = 1,
      .imageUsage = usage,
      .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
      .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
      .presentMode = VK_PRESENT_MODE_FIFO_KHR,
      .clipped = VK_TRUE,
   };
   VkSwapchainKHR sc;
   CHECK(vkCreateSwapchainKHR(dev, &sci, NULL, &sc));
   uint32_t nimg = 0;
   CHECK(vkGetSwapchainImagesKHR(dev, sc, &nimg, NULL));
   VkImage *imgs = calloc(nimg, sizeof(*imgs));
   CHECK(vkGetSwapchainImagesKHR(dev, sc, &nimg, imgs));

   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(pd, &mp);
   VkBufferCreateInfo bci = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                              .size = SIZE * SIZE * 4, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT };
   VkBuffer buf;
   CHECK(vkCreateBuffer(dev, &bci, NULL, &buf));
   VkMemoryRequirements mr;
   vkGetBufferMemoryRequirements(dev, buf, &mr);
   VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size,
      .memoryTypeIndex = find_mem(&mp, mr.memoryTypeBits,
         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) };
   VkDeviceMemory mem;
   CHECK(vkAllocateMemory(dev, &mai, NULL, &mem));
   CHECK(vkBindBufferMemory(dev, buf, mem, 0));
   uint8_t *host;
   CHECK(vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, (void **)&host));

   VkCommandPoolCreateInfo pci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                   .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT };
   VkCommandPool pool;
   CHECK(vkCreateCommandPool(dev, &pci, NULL, &pool));
   VkCommandBufferAllocateInfo cai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                       .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                       .commandBufferCount = 1 };
   VkCommandBuffer cmd;
   CHECK(vkAllocateCommandBuffers(dev, &cai, &cmd));
   VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
   VkFence acquired, done;
   CHECK(vkCreateFence(dev, &fci, NULL, &acquired));
   CHECK(vkCreateFence(dev, &fci, NULL, &done));

   static const uint8_t colors[3][4] = { { 255, 0, 0, 255 }, { 0, 128, 255, 255 }, { 32, 64, 96, 255 } };
   for (int f = 0; f < 3; f++) {
      uint32_t idx;
      CHECK(vkAcquireNextImageKHR(dev, sc, UINT64_MAX, VK_NULL_HANDLE, acquired, &idx));
      CHECK(vkWaitForFences(dev, 1, &acquired, VK_TRUE, UINT64_MAX));
      CHECK(vkResetFences(dev, 1, &acquired));

      VkCommandBufferBeginInfo cbi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                       .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
      CHECK(vkResetCommandBuffer(cmd, 0));
      CHECK(vkBeginCommandBuffer(cmd, &cbi));
      VkImageSubresourceRange rng = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
      VkImageMemoryBarrier b = { .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
         .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = imgs[idx], .subresourceRange = rng };
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           0, 0, NULL, 0, NULL, 1, &b);
      VkClearColorValue cc;
      for (int c = 0; c < 4; c++)
         cc.float32[c] = colors[f][c] / 255.0f;
      vkCmdClearColorImage(cmd, imgs[idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cc, 1, &rng);
      b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
      b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
      b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           0, 0, NULL, 0, NULL, 1, &b);
      VkBufferImageCopy copy = { .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                                 .imageExtent = { SIZE, SIZE, 1 } };
      vkCmdCopyImageToBuffer(cmd, imgs[idx], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buf, 1, &copy);
      b.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
      b.dstAccessMask = 0;
      b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
      b.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                           0, 0, NULL, 0, NULL, 1, &b);
      CHECK(vkEndCommandBuffer(cmd));
      VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                          .commandBufferCount = 1, .pCommandBuffers = &cmd };
      CHECK(vkQueueSubmit(queue, 1, &si, done));
      CHECK(vkWaitForFences(dev, 1, &done, VK_TRUE, UINT64_MAX));
      CHECK(vkResetFences(dev, 1, &done));

      unsigned bad = 0;
      for (uint32_t p = 0; p < SIZE * SIZE; p++)
         if (memcmp(host + 4 * p, colors[f], 4))
            bad++;
      if (bad) {
         fprintf(stderr, "FAILED: frame %d image %u: %u of %u pixels not (%u,%u,%u,%u), first (%u,%u,%u,%u)\n",
                 f, idx, bad, SIZE * SIZE, colors[f][0], colors[f][1], colors[f][2], colors[f][3],
                 host[0], host[1], host[2], host[3]);
         return false;
      }

      VkPresentInfoKHR pi = { .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
                              .swapchainCount = 1, .pSwapchains = &sc, .pImageIndices = &idx };
      CHECK(vkQueuePresentKHR(queue, &pi));
   }

   if (maint1) {
      /* Acquire every image, give them all back unpresented, and acquire
       * again: with nothing released this would wait forever. */
      uint32_t held[8], nheld = 0;
      for (; nheld < nimg && nheld < 8; nheld++) {
         CHECK(vkAcquireNextImageKHR(dev, sc, UINT64_MAX, VK_NULL_HANDLE, acquired, &held[nheld]));
         CHECK(vkWaitForFences(dev, 1, &acquired, VK_TRUE, UINT64_MAX));
         CHECK(vkResetFences(dev, 1, &acquired));
      }
      PFN_vkReleaseSwapchainImagesEXT release =
         (PFN_vkReleaseSwapchainImagesEXT)vkGetDeviceProcAddr(dev, "vkReleaseSwapchainImagesEXT");
      VkReleaseSwapchainImagesInfoEXT rel = { .sType = VK_STRUCTURE_TYPE_RELEASE_SWAPCHAIN_IMAGES_INFO_EXT,
                                              .swapchain = sc, .imageIndexCount = nheld,
                                              .pImageIndices = held };
      CHECK(release(dev, &rel));
      uint32_t idx;
      CHECK(vkAcquireNextImageKHR(dev, sc, 1000000000ull, VK_NULL_HANDLE, acquired, &idx));
      CHECK(vkWaitForFences(dev, 1, &acquired, VK_TRUE, UINT64_MAX));
   }

   vkDeviceWaitIdle(dev);
   vkDestroyFence(dev, acquired, NULL);
   vkDestroyFence(dev, done, NULL);
   vkDestroyCommandPool(dev, pool, NULL);
   vkUnmapMemory(dev, mem);
   vkDestroyBuffer(dev, buf, NULL);
   vkFreeMemory(dev, mem, NULL);
   vkDestroySwapchainKHR(dev, sc, NULL);
   free(imgs);
   vkDestroyDevice(dev, NULL);
   PFN_vkDestroySurfaceKHR destroy_surface =
      (PFN_vkDestroySurfaceKHR)vkGetInstanceProcAddr(inst, "vkDestroySurfaceKHR");
   destroy_surface(inst, surface, NULL);
   vkDestroyInstance(inst, NULL);
   printf("headless: 3 frames presented%s\n", maint1 ? ", images released and reacquired" : "");
   return true;
}

int
main(void)
{
   if (!run())
      return 1;
   printf("PASSED!\n");
   return 0;
}
