/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * twoinst -- two VkInstances in one process, each with its own device, both
 * running on the Vortex device. Each instance enumerates its own physical
 * device, so vortexpipe builds a second screen while the first one's device
 * has already run. Sequence (add1.comp: data[i] += 1 per dispatch):
 *
 *   A: instance + device, dispatch        -> i + 1
 *   B: second instance + device, dispatch -> i + 1 (A still alive)
 *   B destroyed (device, then instance)
 *   A: dispatch again on its buffer       -> i + 2 (A outlives B's teardown)
 *   A destroyed; C: a third instance after the last one went -> i + 1
 *
 * Every dispatch must run on the device (STRICT=1), and every result is
 * checked exactly. TWOINST_BITE=1 builds every expectation off by one: the
 * known-bad control.
 */

#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N 256u

#define CHECK(x) do {                                              \
   VkResult _r = (x);                                              \
   if (_r != VK_SUCCESS) {                                         \
      printf("FAILED (twoinst: %s -> VkResult %d)\n", #x, (int)_r); \
      exit(1);                                                     \
   }                                                               \
} while (0)

struct ctx {
   const char *name;
   VkInstance inst;
   VkPhysicalDevice pd;
   VkDevice dev;
   VkQueue queue;
   uint32_t qf;
   VkBuffer buf;
   VkDeviceMemory mem;
   VkShaderModule sm;
   VkDescriptorSetLayout dsl;
   VkPipelineLayout pl;
   VkPipeline pipe;
   VkDescriptorPool dp;
   VkDescriptorSet ds;
   VkCommandPool cp;
   uint32_t local_size;
};

static uint32_t *spv;
static size_t spv_size;
static int bite;

static void
read_spirv(const char *path)
{
   FILE *f = fopen(path, "rb");
   if (!f) { printf("FAILED (twoinst: cannot open %s)\n", path); exit(1); }
   fseek(f, 0, SEEK_END);
   long sz = ftell(f);
   fseek(f, 0, SEEK_SET);
   spv = malloc((size_t)sz);
   if (!spv || fread(spv, 1, (size_t)sz, f) != (size_t)sz) {
      printf("FAILED (twoinst: cannot read %s)\n", path);
      exit(1);
   }
   fclose(f);
   spv_size = (size_t)sz;
}

static void
ctx_create(struct ctx *c, const char *name)
{
   memset(c, 0, sizeof(*c));
   c->name = name;
   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = name, .apiVersion = VK_API_VERSION_1_1,
   };
   VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app,
   };
   CHECK(vkCreateInstance(&ici, NULL, &c->inst));
   uint32_t npd = 1;
   CHECK(vkEnumeratePhysicalDevices(c->inst, &npd, &c->pd));
   if (npd == 0) { printf("FAILED (twoinst: %s: no physical device)\n", name); exit(1); }
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(c->pd, &props);
   printf("device: %s (instance %s)\n", props.deviceName, name);

   uint32_t nqf = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(c->pd, &nqf, NULL);
   VkQueueFamilyProperties *qfp = calloc(nqf, sizeof(*qfp));
   vkGetPhysicalDeviceQueueFamilyProperties(c->pd, &nqf, qfp);
   c->qf = UINT32_MAX;
   for (uint32_t i = 0; i < nqf; i++)
      if (qfp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { c->qf = i; break; }
   free(qfp);
   if (c->qf == UINT32_MAX) { printf("FAILED (twoinst: no compute queue)\n"); exit(1); }

   float prio = 1.0f;
   VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = c->qf, .queueCount = 1, .pQueuePriorities = &prio,
   };
   VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
   };
   CHECK(vkCreateDevice(c->pd, &dci, NULL, &c->dev));
   vkGetDeviceQueue(c->dev, c->qf, 0, &c->queue);

   const VkDeviceSize bytes = (VkDeviceSize)N * sizeof(float);
   VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = bytes,
      .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
   };
   CHECK(vkCreateBuffer(c->dev, &bci, NULL, &c->buf));
   VkMemoryRequirements mr;
   vkGetBufferMemoryRequirements(c->dev, c->buf, &mr);
   VkPhysicalDeviceMemoryProperties mp;
   vkGetPhysicalDeviceMemoryProperties(c->pd, &mp);
   const VkMemoryPropertyFlags want =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   uint32_t mt = UINT32_MAX;
   for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
      if ((mr.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) {
         mt = i;
         break;
      }
   if (mt == UINT32_MAX) { printf("FAILED (twoinst: no host-visible memory)\n"); exit(1); }
   VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size, .memoryTypeIndex = mt,
   };
   CHECK(vkAllocateMemory(c->dev, &mai, NULL, &c->mem));
   CHECK(vkBindBufferMemory(c->dev, c->buf, c->mem, 0));
   float *p;
   CHECK(vkMapMemory(c->dev, c->mem, 0, bytes, 0, (void **)&p));
   for (uint32_t i = 0; i < N; i++)
      p[i] = (float)i;
   vkUnmapMemory(c->dev, c->mem);

   VkShaderModuleCreateInfo smci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = spv_size, .pCode = spv,
   };
   CHECK(vkCreateShaderModule(c->dev, &smci, NULL, &c->sm));
   VkDescriptorSetLayoutBinding dslb = {
      .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
   };
   VkDescriptorSetLayoutCreateInfo dslci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 1, .pBindings = &dslb,
   };
   CHECK(vkCreateDescriptorSetLayout(c->dev, &dslci, NULL, &c->dsl));
   VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &c->dsl,
   };
   CHECK(vkCreatePipelineLayout(c->dev, &plci, NULL, &c->pl));

   uint32_t dev_max_x = props.limits.maxComputeWorkGroupSize[0];
   c->local_size = dev_max_x < 64u ? dev_max_x : 64u;
   while (c->local_size > 1 && (N % c->local_size) != 0)
      c->local_size >>= 1;
   VkSpecializationMapEntry sme = { .constantID = 0, .offset = 0, .size = sizeof(uint32_t) };
   VkSpecializationInfo spec = {
      .mapEntryCount = 1, .pMapEntries = &sme, .dataSize = sizeof(uint32_t), .pData = &c->local_size,
   };
   VkComputePipelineCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = c->sm, .pName = "main",
         .pSpecializationInfo = &spec,
      },
      .layout = c->pl,
   };
   CHECK(vkCreateComputePipelines(c->dev, VK_NULL_HANDLE, 1, &cpci, NULL, &c->pipe));

   VkDescriptorPoolSize dps = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1 };
   VkDescriptorPoolCreateInfo dpci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &dps,
   };
   CHECK(vkCreateDescriptorPool(c->dev, &dpci, NULL, &c->dp));
   VkDescriptorSetAllocateInfo dsai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = c->dp, .descriptorSetCount = 1, .pSetLayouts = &c->dsl,
   };
   CHECK(vkAllocateDescriptorSets(c->dev, &dsai, &c->ds));
   VkDescriptorBufferInfo dbi = { .buffer = c->buf, .offset = 0, .range = bytes };
   VkWriteDescriptorSet wds = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = c->ds, .dstBinding = 0,
      .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbi,
   };
   vkUpdateDescriptorSets(c->dev, 1, &wds, 0, NULL);
   VkCommandPoolCreateInfo cmpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = c->qf,
   };
   CHECK(vkCreateCommandPool(c->dev, &cmpci, NULL, &c->cp));
}

/* One dispatch of data[i] += 1; returns the mismatches against i + want_add. */
static unsigned
ctx_run(struct ctx *c, unsigned want_add)
{
   VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = c->cp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1,
   };
   VkCommandBuffer cb;
   CHECK(vkAllocateCommandBuffers(c->dev, &cbai, &cb));
   VkCommandBufferBeginInfo cbbi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   CHECK(vkBeginCommandBuffer(cb, &cbbi));
   vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipe);
   vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, c->pl, 0, 1, &c->ds, 0, NULL);
   vkCmdDispatch(cb, N / c->local_size, 1, 1);
   CHECK(vkEndCommandBuffer(cb));
   VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb };
   CHECK(vkQueueSubmit(c->queue, 1, &si, VK_NULL_HANDLE));
   CHECK(vkQueueWaitIdle(c->queue));
   vkFreeCommandBuffers(c->dev, c->cp, 1, &cb);

   float *p;
   CHECK(vkMapMemory(c->dev, c->mem, 0, (VkDeviceSize)N * sizeof(float), 0, (void **)&p));
   unsigned bad = 0;
   for (uint32_t i = 0; i < N; i++) {
      const float want = (float)i + (float)want_add + (bite ? 1.0f : 0.0f);
      if (p[i] != want) {
         if (bad < 4)
            printf("  %s: data[%u] = %g, expected %g\n", c->name, i, p[i], want);
         bad++;
      }
   }
   vkUnmapMemory(c->dev, c->mem);
   printf("%s: %s (data[i] = i + %u)\n", c->name, bad ? "FAIL" : "ok", want_add);
   return bad;
}

static void
ctx_destroy(struct ctx *c)
{
   vkDestroyCommandPool(c->dev, c->cp, NULL);
   vkDestroyDescriptorPool(c->dev, c->dp, NULL);
   vkDestroyPipeline(c->dev, c->pipe, NULL);
   vkDestroyPipelineLayout(c->dev, c->pl, NULL);
   vkDestroyDescriptorSetLayout(c->dev, c->dsl, NULL);
   vkDestroyShaderModule(c->dev, c->sm, NULL);
   vkFreeMemory(c->dev, c->mem, NULL);
   vkDestroyBuffer(c->dev, c->buf, NULL);
   vkDestroyDevice(c->dev, NULL);
   vkDestroyInstance(c->inst, NULL);
}

int
main(int argc, char **argv)
{
   read_spirv(argc > 1 ? argv[1] : "add1.comp.spv");
   bite = getenv("TWOINST_BITE") && atoi(getenv("TWOINST_BITE"));

   struct ctx a, b, c;
   unsigned bad = 0;
   ctx_create(&a, "A");
   bad += ctx_run(&a, 1);
   ctx_create(&b, "B");
   bad += ctx_run(&b, 1);
   ctx_destroy(&b);
   bad += ctx_run(&a, 2);
   ctx_destroy(&a);
   ctx_create(&c, "C");
   bad += ctx_run(&c, 1);
   ctx_destroy(&c);
   free(spv);

   if (bad) {
      printf("FAILED (twoinst: %u mismatches)\n", bad);
      return 1;
   }
   printf("PASSED (twoinst: 3 instances, 4 dispatches)\n");
   return 0;
}
