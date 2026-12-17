/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * 32-bit sin, cos and tan against double-precision references, within the
 * precision Vulkan requires (Precision and Operation of SPIR-V Instructions):
 *   sin, cos: absolute error 2^-11 inside [-pi, pi]; Vulkan bounds nothing
 *             outside, where the CTS (dEQP-VK.glsl.builtin.precision) allows
 *             |x| 2^-12, and that is the bound checked here;
 *   tan:      derived from sin(x) / cos(x) -- the sin and cos bounds carried
 *             through the quotient, plus the division's 2.5 ULP.
 * 4096 inputs each. sin and cos: half densely over [-pi, pi], then both signs
 * of (pi, 8192] and (8192, 2^22] spread over the exponents, and a set of
 * specials: every finite argument (up to FLT_MAX) must give a value in
 * [-1, 1], +-Inf and NaN must give NaN. tan: [-pi, pi], including the
 * neighbourhoods of +-pi/2.
 *
 * Vortex has no D extension, so libm's sinf/cosf run their double arithmetic
 * (__sindf, __cosdf, __rem_pio2f, __rem_pio2_large) in software; the Makefile
 * bounds the instructions the device retires, which only an inline evaluation
 * meets.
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

/* sin/cos absolute bound: Vulkan's 2^-11 inside [-pi, pi], the CTS's |x| 2^-12
 * outside (pi itself rounds up to a float just outside: still 2^-11 there). */
static double
trig_bound(double x)
{
   return fabs(x) <= (double)(float)M_PI ? ldexp(1.0, -11) : fabs(x) * ldexp(1.0, -12);
}

/* An argument for sin/cos input i (seeded stream s). */
static float
trig_input(uint32_t i, uint32_t *s)
{
   static const float special[] = {
      0.0f, -0.0f, INFINITY, -INFINITY, NAN, 3.4028235e38f, -3.4028235e38f, 1.0e30f,
      -2.5e12f, 1.0e9f, 4194305.0f, -4194304.0f, 1.4e-45f, -1.0e-38f, 3.14159274f, -3.14159274f,
      1.57079637f, -1.57079637f, 8192.5f, 100000.0f,
   };
   const unsigned nsp = sizeof(special) / sizeof(special[0]);
   double u = frand(s), v = frand(s);
   switch (i % 8) {
   case 0: case 1: case 2: case 3:
      return (float)(M_PI * (2.0 * u - 1.0));
   case 4: case 5:   /* (pi, 8192], log-uniform, both signs */
      return (float)((v < 0.5 ? -1.0 : 1.0) * M_PI * pow(8192.0 / M_PI, u));
   case 6:           /* (8192, 2^22] */
      return (float)((v < 0.5 ? -1.0 : 1.0) * 8192.0 * pow(512.0, u));
   default:
      return special[(i / 8) % nsp];
   }
}

/* Checks one sin/cos result g of x against the reference r; returns the error
 * as a fraction of its bound (> 1 fails; a NaN where one is required or a finite
 * value out of [-1, 1] counts as failing). */
static double
trig_check(double x, double r, double g)
{
   if (isinf(x) || isnan(x))
      return isnan(g) ? 0.0 : INFINITY;
   if (!(fabs(g) <= 1.0))
      return INFINITY;
   return fabs(g - r) / trig_bound(x);
}

int
main(void)
{
   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "vortexpipe-trig",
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
   uint32_t seed_s = 12345u, seed_c = 54321u, seed_t = 777u;
   float *in = map[0];
   for (uint32_t i = 0; i < N; i++) {
      in[4 * i + 0] = trig_input(i, &seed_s);
      in[4 * i + 1] = trig_input(i + 3, &seed_c);   /* specials at other lanes than sin's */
      double u = frand(&seed_t);
      float z = (float)(M_PI * (2.0 * u - 1.0));
      if (i % 16 == 15)   /* within ~1e-3 of +-pi/2, where tan is steep */
         z = (float)((u < 0.5 ? -1.0 : 1.0) * (M_PI_2 + 2e-3 * (frand(&seed_t) - 0.5)));
      in[4 * i + 2] = z;
      in[4 * i + 3] = 0.0f;
   }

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
   static const char *const name[3] = { "sin", "cos", "tan" };
   static float out[3][N];
   for (unsigned k = 0; k < 3; k++) {
      /* vortexpipe compiles each shader in a directory of its own here. */
      const char *elf_dir = getenv("TFU_ELF_DIR");
      if (elf_dir) {
         char dir[4096];
         snprintf(dir, sizeof dir, "%s/%s", elf_dir, name[k]);
         setenv("TMPDIR", dir, 1);
      }

      memset(map[1], 0, N * 16);
      size_t sz = 0;
      char path[64];
      snprintf(path, sizeof path, "%s.spv", name[k]);
      uint32_t *spv = read_spirv(path, &sz);
      if (!spv) return 1;
      VkShaderModuleCreateInfo smci = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sz, .pCode = spv,
      };
      VkShaderModule cs;
      CHECK(vkCreateShaderModule(dev, &smci, NULL, &cs));
      free(spv);
      VkComputePipelineCreateInfo cpci = {
         .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
         .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = cs, .pName = "main" },
         .layout = pl,
      };
      VkPipeline pipe;
      CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe));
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
      memcpy(out[k], map[1], sizeof(out[k]));
      vkDestroyPipeline(dev, pipe, NULL);
      vkDestroyShaderModule(dev, cs, NULL);
   }

   unsigned bad[3] = { 0, 0, 0 }, checked[3] = { 0, 0, 0 };
   double worst[3] = { 0, 0, 0 };
   for (uint32_t i = 0; i < N; i++) {
      /* sin, cos */
      for (unsigned k = 0; k < 2; k++) {
         double x = in[4 * i + k], r = k ? cos(x) : sin(x), g = out[k][i];
         double e = trig_check(x, r, g);
         checked[k]++;
         if (e > worst[k] && isfinite(e)) worst[k] = e;
         if (!(e <= 1.0)) {
            if (bad[k]++ < 4) printf("  %s(%.9g) = %.9g, expected %.9g\n", k ? "cos" : "sin", x, g, r);
         }
      }
      /* tan: |(s + ds) / (c + dc) - s / c| <= 2^-11 (|s| + |c|) / (|c| (|c| - 2^-11))
       * for |ds|, |dc| <= 2^-11; where |c| <= 2^-11 any value is allowed. */
      double x = in[4 * i + 2], s = sin(x), c = cos(x), r = s / c, g = out[2][i];
      const double eps = ldexp(1.0, -11);
      if (fabs(c) <= eps)
         continue;
      double bnd = eps * (fabs(s) + fabs(c)) / (fabs(c) * (fabs(c) - eps)) + 2.5 * ulp(r);
      double e = fabs(g - r) / bnd;
      checked[2]++;
      if (e > worst[2]) worst[2] = e;
      if (!(e <= 1.0)) {
         if (bad[2]++ < 4) printf("  tan(%.9g) = %.9g, expected %.9g\n", x, g, r);
      }
   }
   /* Tear the device down: vortexpipe reports the device's retired
    * instructions (the Makefile's bound) when its screen is destroyed. */
   vkUnmapMemory(dev, mem[0]);
   vkUnmapMemory(dev, mem[1]);
   vkDestroyCommandPool(dev, cp, NULL);
   vkDestroyDescriptorPool(dev, dpool, NULL);
   vkDestroyPipelineLayout(dev, pl, NULL);
   vkDestroyDescriptorSetLayout(dev, dsl, NULL);
   for (unsigned i = 0; i < 2; i++) {
      vkDestroyBuffer(dev, buf[i], NULL);
      vkFreeMemory(dev, mem[i], NULL);
   }
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(inst, NULL);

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
   printf("PASSED (sin, cos and tan within Vulkan's precision)\n");
   return 0;
}
