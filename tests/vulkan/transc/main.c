/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * 32-bit exp2, log2 and pow against double-precision references, within the
 * precision Vulkan requires (Precision and Operation of SPIR-V Instructions):
 *   exp2: 3 + 2|x| ULP;
 *   log2: 3 ULP outside [0.5, 2.0], absolute 2^-21 inside;
 *   pow:  inherited from exp2(y * log2(x)) -- here the exp2 bound at t = y log2 x
 *         plus the log2 bound and the product's rounding carried through 2^t.
 * 4096 inputs each: exp2 over [-126, 127] and densely over [-2, 2]; log2 over
 * the normal range and densely over [0.5, 2]; pow over x in (0, 1e4], y in
 * [-8, 8], with Quake II RTX's PQ transfer shapes (x^0.159, x^78.8) included.
 *
 * Vortex has no D extension, so libm's powf/exp2f/log2f run their double
 * arithmetic in software; the Makefile bounds the instructions the device
 * retires, which only an inline evaluation meets.
 *
 * Run against lavapipe with GALLIUM_DRIVER=vortexpipe.
 */

#include <vulkan/vulkan.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N 4096u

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

/* One ULP of a float32 value, in double. */
static double
ulp(double v)
{
   float a = fabsf((float)v);
   return (double)nextafterf(a, INFINITY) - (double)a;
}

/* Deterministic inputs in [0, 1). */
static double
frand(uint32_t *s)
{
   *s = *s * 1664525u + 1013904223u;
   return (*s >> 8) * (1.0 / 16777216.0);
}

static double
log2_bound(double x, double l)
{
   return (x >= 0.5 && x <= 2.0) ? ldexp(1.0, -21) : 3.0 * ulp(l);
}

int
main(int argc, char **argv)
{
   const char *cs_path = (argc > 1) ? argv[1] : "transc.comp.spv";

   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "vortexpipe-transc",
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
   const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

   VkBuffer buf[2];
   VkDeviceMemory mem[2];
   float *map[2];
   for (unsigned i = 0; i < 2; i++) {
      VkBufferCreateInfo bci = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .size = N * 16, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
      };
      CHECK(vkCreateBuffer(dev, &bci, NULL, &buf[i]));
      VkMemoryRequirements mr;
      vkGetBufferMemoryRequirements(dev, buf[i], &mr);
      VkMemoryAllocateInfo mai = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = mr.size, .memoryTypeIndex = find_mem(&mp, mr.memoryTypeBits, host),
      };
      CHECK(vkAllocateMemory(dev, &mai, NULL, &mem[i]));
      CHECK(vkBindBufferMemory(dev, buf[i], mem[i], 0));
      CHECK(vkMapMemory(dev, mem[i], 0, VK_WHOLE_SIZE, 0, (void **)&map[i]));
   }

   /* Inputs. */
   uint32_t seed = 12345u;
   float *in = map[0];
   for (uint32_t i = 0; i < N; i++) {
      double u = frand(&seed);
      in[4 * i + 0] = (float)((i & 1) ? -126.0 + 253.0 * u : -2.0 + 4.0 * u);
      double v = frand(&seed);
      in[4 * i + 1] = (float)((i & 1) ? ldexp(1.0, -126) * pow(2.0, 253.0 * v) : 0.5 + 1.5 * v);
      double px = frand(&seed), py = frand(&seed);
      float x = (float)(1e-4 + 1e4 * px * px), y = (float)(-8.0 + 16.0 * py);
      if (i % 4 == 2) { x = (float)(px * 0.01); y = 0.1593017578125f; }   /* PQ m1 */
      if (i % 4 == 3) { x = (float)(0.8359375 + 0.16 * px); y = 78.84375f; } /* PQ m2 */
      in[4 * i + 2] = x;
      in[4 * i + 3] = y;
   }
   memset(map[1], 0, N * 16);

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
   for (unsigned i = 0; i < 2; i++)
      b[i] = (VkDescriptorSetLayoutBinding){
         .binding = i, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      };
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
   VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 };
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
   VkDescriptorBufferInfo dbi[2];
   VkWriteDescriptorSet wds[2];
   for (unsigned i = 0; i < 2; i++) {
      dbi[i] = (VkDescriptorBufferInfo){ buf[i], 0, VK_WHOLE_SIZE };
      wds[i] = (VkWriteDescriptorSet){
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = dset, .dstBinding = i,
         .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         .pBufferInfo = &dbi[i],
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
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dset, 0, NULL);
   vkCmdDispatch(cmd, N / 16, 1, 1);
   VkMemoryBarrier mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
   };
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                        0, 1, &mb, 0, NULL, 0, NULL);
   CHECK(vkEndCommandBuffer(cmd));
   VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd,
   };
   CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
   CHECK(vkQueueWaitIdle(queue));

   static float out[4 * N];
   memcpy(out, map[1], sizeof(out));
   unsigned bad[3] = { 0, 0, 0 }, checked[3] = { 0, 0, 0 };
   double worst[3] = { 0, 0, 0 };
   for (uint32_t i = 0; i < N; i++) {
      /* exp2 */
      double x = in[4 * i + 0], r = exp2(x), g = out[4 * i + 0];
      double bnd = (3.0 + 2.0 * fabs(x)) * ulp(r);
      double e = fabs(g - r) / bnd;
      checked[0]++;
      if (e > worst[0]) worst[0] = e;
      if (!(e <= 1.0)) {
         if (bad[0]++ < 4) printf("  exp2(%.9g) = %.9g, expected %.9g\n", x, g, r);
      }
      /* log2 */
      x = in[4 * i + 1]; r = log2(x); g = out[4 * i + 1];
      e = fabs(g - r) / log2_bound(x, r);
      checked[1]++;
      if (e > worst[1]) worst[1] = e;
      if (!(e <= 1.0)) {
         if (bad[1]++ < 4) printf("  log2(%.9g) = %.9g, expected %.9g\n", x, g, r);
      }
      /* pow */
      x = in[4 * i + 2];
      double y = in[4 * i + 3], l = log2(x), t = y * l;
      r = exp2(t);
      if (r > 1e38 || r < 1e-37)
         continue;   /* outside the normal range of the result */
      double et = fabs(y) * log2_bound(x, l) + 0.5 * ulp(t);
      bnd = (3.0 + 2.0 * fabs(t)) * ulp(r) + r * M_LN2 * et;
      g = out[4 * i + 2];
      e = fabs(g - r) / bnd;
      checked[2]++;
      if (e > worst[2]) worst[2] = e;
      if (!(e <= 1.0)) {
         if (bad[2]++ < 4) printf("  pow(%.9g, %.9g) = %.9g, expected %.9g\n", x, y, g, r);
      }
   }
   /* Tear the device down: vortexpipe reports the device's retired
    * instructions (the Makefile's bound) when its screen is destroyed. */
   vkUnmapMemory(dev, mem[0]);
   vkUnmapMemory(dev, mem[1]);
   vkDestroyCommandPool(dev, cp, NULL);
   vkDestroyDescriptorPool(dev, dpool, NULL);
   vkDestroyPipeline(dev, pipe, NULL);
   vkDestroyPipelineLayout(dev, pl, NULL);
   vkDestroyDescriptorSetLayout(dev, dsl, NULL);
   vkDestroyShaderModule(dev, cs, NULL);
   for (unsigned i = 0; i < 2; i++) {
      vkDestroyBuffer(dev, buf[i], NULL);
      vkFreeMemory(dev, mem[i], NULL);
   }
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(inst, NULL);

   const char *name[3] = { "exp2", "log2", "pow" };
   unsigned failed = 0;
   for (unsigned k = 0; k < 3; k++) {
      printf("%s: %s (%u checked, worst %.3f of the bound)\n", name[k],
             bad[k] ? "FAIL" : "pass", checked[k], worst[k]);
      if (bad[k]) failed++;
   }
   if (failed) {
      printf("FAILED (%u function(s))\n", failed);
      return 1;
   }
   printf("PASSED (exp2, log2 and pow within Vulkan's precision)\n");
   return 0;
}
