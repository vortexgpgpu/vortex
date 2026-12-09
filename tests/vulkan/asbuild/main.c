/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * Acceleration structures on the device, traced by ray queries on the RTU.
 *
 * A BLAS of 18 triangles (a 3x3 grid of unit tiles) and a TLAS of three
 * translated instances of it. Each phase traces one ray per pixel and checks,
 * against the host's own answer, the instance's custom index, the primitive
 * and the triangle's vertices fetched from the BLAS:
 *
 *   1. build -> trace
 *   2. the TLAS rebuilt with its instances moved and re-indexed -> trace
 *   3. the compacted and serialization sizes; the BLAS and the TLAS compacted
 *      into structures of the compacted size, a TLAS over the compacted BLAS
 *      -> trace both
 *   4. the compacted BLAS and TLAS serialized; the BLAS deserialized somewhere
 *      new, the TLAS's instance list pointed at it and deserialized, the old
 *      BLAS cleared -> trace
 *   5. a TLAS whose instance 0 is null, so its leaf slot 0 is a hole the tree
 *      skips -> trace; serialized and deserialized -> trace
 */

#include <vulkan/vulkan.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define WIDTH   32u
#define HEIGHT  8u
#define WORDS   12u
#define NINST   3u
#define NTRIS   18u

#define CHECK(x) do {                                              \
   VkResult _r = (x);                                              \
   if (_r != VK_SUCCESS) {                                         \
      fprintf(stderr, "FAILED: %s -> VkResult %d\n", #x, (int)_r); \
      exit(1);                                                     \
   }                                                               \
} while (0)

#define FAIL(...) do { printf("FAILED: " __VA_ARGS__); printf("\n"); exit(1); } while (0)

static VkDevice dev;
static VkQueue queue;
static VkCommandPool pool;
static VkPhysicalDeviceMemoryProperties memprops;

static PFN_vkCreateAccelerationStructureKHR            p_CreateAS;
static PFN_vkGetAccelerationStructureBuildSizesKHR     p_GetSizes;
static PFN_vkCmdBuildAccelerationStructuresKHR         p_CmdBuild;
static PFN_vkGetAccelerationStructureDeviceAddressKHR  p_GetASAddr;
static PFN_vkCmdWriteAccelerationStructuresPropertiesKHR p_CmdWriteProps;
static PFN_vkCmdCopyAccelerationStructureKHR           p_CmdCopyAS;
static PFN_vkCmdCopyAccelerationStructureToMemoryKHR   p_CmdCopyToMem;
static PFN_vkCmdCopyMemoryToAccelerationStructureKHR   p_CmdCopyFromMem;

struct buf {
   VkBuffer b;
   VkDeviceMemory m;
   VkDeviceSize size;
   void *map;
};

struct as {
   VkAccelerationStructureKHR h;
   struct buf mem;
};

/* A float's bits, read as the float. */
static float
f32(uint32_t bits)
{
   float f;
   memcpy(&f, &bits, sizeof(f));
   return f;
}

static uint32_t
find_mem(uint32_t bits, VkMemoryPropertyFlags want)
{
   for (uint32_t i = 0; i < memprops.memoryTypeCount; i++)
      if ((bits & (1u << i)) && (memprops.memoryTypes[i].propertyFlags & want) == want)
         return i;
   return UINT32_MAX;
}

static struct buf
make_buffer(VkDeviceSize size, VkBufferUsageFlags usage)
{
   struct buf r = { .size = size };
   VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size,
      .usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
               VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };
   CHECK(vkCreateBuffer(dev, &bci, NULL, &r.b));
   VkMemoryRequirements mr;
   vkGetBufferMemoryRequirements(dev, r.b, &mr);
   uint32_t mt = find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   if (mt == UINT32_MAX)
      FAIL("no host-visible memory");
   VkMemoryAllocateFlagsInfo mafi = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &mafi,
      .allocationSize = mr.size, .memoryTypeIndex = mt,
   };
   CHECK(vkAllocateMemory(dev, &mai, NULL, &r.m));
   CHECK(vkBindBufferMemory(dev, r.b, r.m, 0));
   CHECK(vkMapMemory(dev, r.m, 0, VK_WHOLE_SIZE, 0, &r.map));
   return r;
}

static VkDeviceAddress
buffer_addr(VkBuffer b)
{
   VkBufferDeviceAddressInfo i = { .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
                                   .buffer = b };
   return vkGetBufferDeviceAddress(dev, &i);
}

static VkDeviceAddress
as_addr(VkAccelerationStructureKHR h)
{
   VkAccelerationStructureDeviceAddressInfoKHR i = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
      .accelerationStructure = h,
   };
   return p_GetASAddr(dev, &i);
}

static struct as
make_as(VkAccelerationStructureTypeKHR type, VkDeviceSize size)
{
   struct as r;
   r.mem = make_buffer(size, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR);
   VkAccelerationStructureCreateInfoKHR ci = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
      .buffer = r.mem.b, .size = size, .type = type,
   };
   CHECK(p_CreateAS(dev, &ci, NULL, &r.h));
   return r;
}

static VkCommandBuffer
begin(void)
{
   VkCommandBufferAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1,
   };
   VkCommandBuffer cmd;
   CHECK(vkAllocateCommandBuffers(dev, &ai, &cmd));
   VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                   .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
   CHECK(vkBeginCommandBuffer(cmd, &bi));
   return cmd;
}

static void
barrier(VkCommandBuffer cmd)
{
   VkMemoryBarrier mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
   };
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
}

static void
submit(VkCommandBuffer cmd)
{
   CHECK(vkEndCommandBuffer(cmd));
   VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                       .commandBufferCount = 1, .pCommandBuffers = &cmd };
   CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
   CHECK(vkQueueWaitIdle(queue));
   vkFreeCommandBuffers(dev, pool, 1, &cmd);
}

/* Build `geom` into a new structure (allowing compaction), recorded in `cmd`. */
static struct as
build(VkCommandBuffer cmd, VkAccelerationStructureTypeKHR type,
      const VkAccelerationStructureGeometryKHR *geom, uint32_t count)
{
   VkAccelerationStructureBuildGeometryInfoKHR bgi = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = type,
      .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
               VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR,
      .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
      .geometryCount = 1, .pGeometries = geom,
   };
   VkAccelerationStructureBuildSizesInfoKHR sizes = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
   };
   p_GetSizes(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bgi, &count, &sizes);
   struct as r = make_as(type, sizes.accelerationStructureSize);
   struct buf scratch = make_buffer(sizes.buildScratchSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
   bgi.dstAccelerationStructure = r.h;
   bgi.scratchData.deviceAddress = buffer_addr(scratch.b);
   VkAccelerationStructureBuildRangeInfoKHR range = { .primitiveCount = count };
   const VkAccelerationStructureBuildRangeInfoKHR *pr = &range;
   p_CmdBuild(cmd, 1, &bgi, &pr);
   barrier(cmd);
   return r;
}

static VkAccelerationStructureGeometryKHR
instances_geom(VkDeviceAddress data)
{
   return (VkAccelerationStructureGeometryKHR){
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
      .geometry.instances = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
         .data.deviceAddress = data,
      },
   };
}

/* Instance k at x = origin_x[k], plane z = -1 - k, custom index custom0 + k;
 * an instance whose bit is set in `inactive` names no BLAS. */
struct layout {
   float origin_x[NINST];
   uint32_t custom0;
   uint32_t inactive;
};

static void
write_instances(struct buf *ib, const struct layout *l, VkDeviceAddress blas)
{
   VkAccelerationStructureInstanceKHR *in = ib->map;
   for (uint32_t k = 0; k < NINST; k++) {
      in[k] = (VkAccelerationStructureInstanceKHR){
         .transform = {{ { 1, 0, 0, l->origin_x[k] }, { 0, 1, 0, 0 },
                         { 0, 0, 1, -1.0f - (float)k } }},
         .instanceCustomIndex = l->custom0 + k,
         .mask = 0xff,
         .flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR,
         .accelerationStructureReference = (l->inactive >> k) & 1u ? 0 : blas,
      };
   }
}

/* The host's answer for pixel (i, j) under layout `l`. */
static void
expect(const struct layout *l, uint32_t i, uint32_t j, uint32_t *w)
{
   memset(w, 0, WORDS * sizeof(*w));
   const float x = ((float)i + 0.5f) * (12.0f / WIDTH);
   const float y = ((float)j + 0.25f) * (3.0f / HEIGHT);
   int best = -1;
   for (uint32_t k = 0; k < NINST; k++) {
      /* the nearest plane down -Z from z=10 is the highest: the smallest k */
      if (!((l->inactive >> k) & 1u) && x >= l->origin_x[k] && x < l->origin_x[k] + 3.0f &&
          y < 3.0f && best < 0)
         best = (int)k;
   }
   if (best < 0)
      return;
   const float lx = x - l->origin_x[best];
   const uint32_t tx = (uint32_t)lx, ty = (uint32_t)y;
   const float fx = lx - (float)tx, fy = y - (float)ty;
   const uint32_t half = (fx + fy) < 1.0f ? 0u : 1u;
   float v[9];
   if (half == 0) {
      const float t[9] = { tx, ty, 0, tx + 1, ty, 0, tx, ty + 1, 0 };
      memcpy(v, t, sizeof(v));
   } else {
      const float t[9] = { tx + 1, ty, 0, tx + 1, ty + 1, 0, tx, ty + 1, 0 };
      memcpy(v, t, sizeof(v));
   }
   w[0] = l->custom0 + (uint32_t)best + 1u;
   w[1] = 2u * (ty * 3u + tx) + half;
   memcpy(w + 2, v, sizeof(v));
}

static VkPipeline pipe;
static VkPipelineLayout pl;
static VkDescriptorSet ds;
static struct buf out;

static void
trace(VkAccelerationStructureKHR tlas, const struct layout *l, const char *what)
{
   VkWriteDescriptorSetAccelerationStructureKHR was = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 1, .pAccelerationStructures = &tlas,
   };
   VkWriteDescriptorSet w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .pNext = &was, .dstSet = ds,
      .dstBinding = 0, .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
   };
   vkUpdateDescriptorSets(dev, 1, &w, 0, NULL);
   memset(out.map, 0xcd, out.size);

   VkCommandBuffer cmd = begin();
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
   vkCmdDispatch(cmd, WIDTH / 8, HEIGHT / 4, 1);
   submit(cmd);

   const uint32_t *got = out.map;
   unsigned bad = 0, hits = 0;
   for (uint32_t j = 0; j < HEIGHT; j++) {
      for (uint32_t i = 0; i < WIDTH; i++) {
         uint32_t e[WORDS];
         expect(l, i, j, e);
         const uint32_t *g = got + (j * WIDTH + i) * WORDS;
         hits += e[0] != 0;
         if (memcmp(e, g, sizeof(e)) != 0) {
            if (bad++ < 4)
               printf("%s: pixel (%u,%u): got custom+1=%u prim=%u v0=(%g,%g,%g), "
                      "expected %u %u (%g,%g,%g)\n", what, i, j, g[0], g[1],
                      f32(g[2]), f32(g[3]), f32(g[4]),
                      e[0], e[1], f32(e[2]), f32(e[3]), f32(e[4]));
         }
      }
   }
   if (bad)
      FAIL("%s: %u of %u pixels wrong", what, bad, WIDTH * HEIGHT);
   printf("%s: %u pixels match (%u hits)\n", what, WIDTH * HEIGHT, hits);
}

static uint32_t *
read_spirv(const char *path, size_t *size)
{
   FILE *f = fopen(path, "rb");
   if (!f)
      FAIL("cannot open %s", path);
   fseek(f, 0, SEEK_END);
   long n = ftell(f);
   fseek(f, 0, SEEK_SET);
   uint32_t *b = malloc((size_t)n);
   if (!b || fread(b, 1, (size_t)n, f) != (size_t)n)
      FAIL("cannot read %s", path);
   fclose(f);
   *size = (size_t)n;
   return b;
}

int
main(int argc, char **argv)
{
   const char *spv_path = argc > 1 ? argv[1] : "asbuild.comp.spv";

   VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
                             .pApplicationName = "vortexpipe-asbuild",
                             .apiVersion = VK_API_VERSION_1_2 };
   VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                                .pApplicationInfo = &app };
   VkInstance inst;
   CHECK(vkCreateInstance(&ici, NULL, &inst));
   uint32_t npd = 1;
   VkPhysicalDevice pd;
   CHECK(vkEnumeratePhysicalDevices(inst, &npd, &pd));
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(pd, &props);
   printf("device: %s\n", props.deviceName);
   vkGetPhysicalDeviceMemoryProperties(pd, &memprops);

   uint32_t nqf = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, NULL);
   VkQueueFamilyProperties qfp[8];
   nqf = nqf > 8 ? 8 : nqf;
   vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, qfp);
   uint32_t qf = UINT32_MAX;
   for (uint32_t i = 0; i < nqf; i++)
      if (qfp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
   if (qf == UINT32_MAX)
      FAIL("no compute queue");

   const char *exts[] = {
      VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
      VK_KHR_RAY_QUERY_EXTENSION_NAME,
      VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
      VK_KHR_RAY_TRACING_POSITION_FETCH_EXTENSION_NAME,
   };
   VkPhysicalDeviceRayTracingPositionFetchFeaturesKHR pff = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_POSITION_FETCH_FEATURES_KHR,
      .rayTracingPositionFetch = VK_TRUE,
   };
   VkPhysicalDeviceRayQueryFeaturesKHR rqf = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
      .pNext = &pff, .rayQuery = VK_TRUE,
   };
   VkPhysicalDeviceAccelerationStructureFeaturesKHR asf = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
      .pNext = &rqf, .accelerationStructure = VK_TRUE,
   };
   VkPhysicalDeviceBufferDeviceAddressFeatures bdaf = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
      .pNext = &asf, .bufferDeviceAddress = VK_TRUE,
   };
   float prio = 1.0f;
   VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                                   .queueFamilyIndex = qf, .queueCount = 1,
                                   .pQueuePriorities = &prio };
   VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &bdaf,
                              .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
                              .enabledExtensionCount = 4, .ppEnabledExtensionNames = exts };
   CHECK(vkCreateDevice(pd, &dci, NULL, &dev));
   vkGetDeviceQueue(dev, qf, 0, &queue);
   VkCommandPoolCreateInfo cpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                    .queueFamilyIndex = qf };
   CHECK(vkCreateCommandPool(dev, &cpci, NULL, &pool));

#define PROC(var, name) var = (void *)vkGetDeviceProcAddr(dev, name); \
   if (!var) FAIL("%s unavailable", name)
   PROC(p_CreateAS, "vkCreateAccelerationStructureKHR");
   PROC(p_GetSizes, "vkGetAccelerationStructureBuildSizesKHR");
   PROC(p_CmdBuild, "vkCmdBuildAccelerationStructuresKHR");
   PROC(p_GetASAddr, "vkGetAccelerationStructureDeviceAddressKHR");
   PROC(p_CmdWriteProps, "vkCmdWriteAccelerationStructuresPropertiesKHR");
   PROC(p_CmdCopyAS, "vkCmdCopyAccelerationStructureKHR");
   PROC(p_CmdCopyToMem, "vkCmdCopyAccelerationStructureToMemoryKHR");
   PROC(p_CmdCopyFromMem, "vkCmdCopyMemoryToAccelerationStructureKHR");

   /* --- the pipeline -------------------------------------------------- */
   size_t spv_size;
   uint32_t *spv = read_spirv(spv_path, &spv_size);
   VkShaderModuleCreateInfo smci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                     .codeSize = spv_size, .pCode = spv };
   VkShaderModule sm;
   CHECK(vkCreateShaderModule(dev, &smci, NULL, &sm));
   free(spv);
   VkDescriptorSetLayoutBinding dslb[2] = {
      { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
        .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
      { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
   };
   VkDescriptorSetLayoutCreateInfo dslci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 2, .pBindings = dslb,
   };
   VkDescriptorSetLayout dsl;
   CHECK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl));
   VkPipelineLayoutCreateInfo plci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                       .setLayoutCount = 1, .pSetLayouts = &dsl };
   CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &pl));
   const uint32_t dims[2] = { WIDTH, HEIGHT };
   VkSpecializationMapEntry sme[2] = { { 0, 0, 4 }, { 1, 4, 4 } };
   VkSpecializationInfo spec = { .mapEntryCount = 2, .pMapEntries = sme,
                                 .dataSize = sizeof(dims), .pData = dims };
   VkComputePipelineCreateInfo cpc = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                 .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main",
                 .pSpecializationInfo = &spec },
      .layout = pl,
   };
   CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpc, NULL, &pipe));
   VkDescriptorPoolSize dps[2] = { { VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1 },
                                   { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1 } };
   VkDescriptorPoolCreateInfo dpci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                                       .maxSets = 1, .poolSizeCount = 2, .pPoolSizes = dps };
   VkDescriptorPool dp;
   CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dp));
   VkDescriptorSetAllocateInfo dsai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                        .descriptorPool = dp, .descriptorSetCount = 1,
                                        .pSetLayouts = &dsl };
   CHECK(vkAllocateDescriptorSets(dev, &dsai, &ds));
   out = make_buffer(WIDTH * HEIGHT * WORDS * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
   VkDescriptorBufferInfo dbi = { .buffer = out.b, .range = VK_WHOLE_SIZE };
   VkWriteDescriptorSet wo = { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds,
                               .dstBinding = 1, .descriptorCount = 1,
                               .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                               .pBufferInfo = &dbi };
   vkUpdateDescriptorSets(dev, 1, &wo, 0, NULL);

   /* --- the BLAS: a 3x3 grid of unit tiles, two triangles each -------- */
   struct buf vb = make_buffer(NTRIS * 3 * 3 * sizeof(float),
                               VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR);
   float *v = vb.map;
   for (uint32_t ty = 0; ty < 3; ty++) {
      for (uint32_t tx = 0; tx < 3; tx++) {
         const float lo[9] = { tx, ty, 0, tx + 1, ty, 0, tx, ty + 1, 0 };
         const float hi[9] = { tx + 1, ty, 0, tx + 1, ty + 1, 0, tx, ty + 1, 0 };
         memcpy(v + (2 * (ty * 3 + tx) + 0) * 9, lo, sizeof(lo));
         memcpy(v + (2 * (ty * 3 + tx) + 1) * 9, hi, sizeof(hi));
      }
   }
   VkAccelerationStructureGeometryKHR tri = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
      .geometry.triangles = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
         .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
         .vertexData.deviceAddress = buffer_addr(vb.b),
         .vertexStride = 3 * sizeof(float),
         .maxVertex = NTRIS * 3 - 1,
         .indexType = VK_INDEX_TYPE_NONE_KHR,
      },
   };
   struct buf ib = make_buffer(NINST * sizeof(VkAccelerationStructureInstanceKHR),
                               VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR);
   VkAccelerationStructureGeometryKHR insts = instances_geom(buffer_addr(ib.b));

   /* --- 1. build -> trace --------------------------------------------- */
   const struct layout l1 = { { 0.0f, 4.0f, 8.0f }, 10, 0u };
   VkCommandBuffer cmd = begin();
   struct as blas = build(cmd, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, &tri, NTRIS);
   submit(cmd);
   write_instances(&ib, &l1, as_addr(blas.h));
   cmd = begin();
   struct as tlas = build(cmd, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, &insts, NINST);
   submit(cmd);
   trace(tlas.h, &l1, "build");

   /* --- 2. the TLAS rebuilt, its instances moved ----------------------- */
   const struct layout l2 = { { 8.0f, 0.0f, 4.0f }, 20, 0u };
   write_instances(&ib, &l2, as_addr(blas.h));
   cmd = begin();
   VkAccelerationStructureBuildGeometryInfoKHR rebuild = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
      .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
               VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR,
      .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
      .dstAccelerationStructure = tlas.h, .geometryCount = 1, .pGeometries = &insts,
   };
   uint32_t ninst = NINST;
   VkAccelerationStructureBuildSizesInfoKHR sizes = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
   };
   p_GetSizes(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &rebuild, &ninst, &sizes);
   struct buf scratch = make_buffer(sizes.buildScratchSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
   rebuild.scratchData.deviceAddress = buffer_addr(scratch.b);
   VkAccelerationStructureBuildRangeInfoKHR range = { .primitiveCount = NINST };
   const VkAccelerationStructureBuildRangeInfoKHR *pr = &range;
   p_CmdBuild(cmd, 1, &rebuild, &pr);
   submit(cmd);
   trace(tlas.h, &l2, "rebuild");

   /* --- 3. sizes, compaction -------------------------------------------- */
   VkQueryPool qp[2];
   const VkQueryType qtype[2] = { VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                                  VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR };
   for (uint32_t q = 0; q < 2; q++) {
      VkQueryPoolCreateInfo qpci = { .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                                     .queryType = qtype[q], .queryCount = 2 };
      CHECK(vkCreateQueryPool(dev, &qpci, NULL, &qp[q]));
   }
   VkAccelerationStructureKHR both[2] = { blas.h, tlas.h };
   cmd = begin();
   for (uint32_t q = 0; q < 2; q++) {
      vkCmdResetQueryPool(cmd, qp[q], 0, 2);
      p_CmdWriteProps(cmd, 2, both, qtype[q], qp[q], 0);
   }
   submit(cmd);
   uint64_t compact[2], serial[2];
   CHECK(vkGetQueryPoolResults(dev, qp[0], 0, 2, sizeof(compact), compact, 8,
                               VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
   CHECK(vkGetQueryPoolResults(dev, qp[1], 0, 2, sizeof(serial), serial, 8,
                               VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
   const VkDeviceSize built[2] = { blas.mem.size, tlas.mem.size };
   for (uint32_t k = 0; k < 2; k++) {
      /* a serialized structure is its bytes after a header and the instance list */
      const uint64_t hdr = 56 + 8 * (k ? NINST : 0);
      if (compact[k] == 0 || compact[k] > built[k] || serial[k] < compact[k] + hdr)
         FAIL("%s sizes: built %llu, compacted %llu, serialized %llu", k ? "TLAS" : "BLAS",
              (unsigned long long)built[k], (unsigned long long)compact[k],
              (unsigned long long)serial[k]);
   }
   printf("sizes: BLAS %llu compacted / %llu serialized, TLAS %llu / %llu\n",
          (unsigned long long)compact[0], (unsigned long long)serial[0],
          (unsigned long long)compact[1], (unsigned long long)serial[1]);

   struct as cblas = make_as(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, compact[0]);
   struct as ctlas = make_as(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, compact[1]);
   cmd = begin();
   VkCopyAccelerationStructureInfoKHR cp = {
      .sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR,
      .src = blas.h, .dst = cblas.h, .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR,
   };
   p_CmdCopyAS(cmd, &cp);
   cp.src = tlas.h;
   cp.dst = ctlas.h;
   p_CmdCopyAS(cmd, &cp);
   submit(cmd);
   trace(ctlas.h, &l2, "compacted TLAS");

   const struct layout l3 = { { 4.0f, 8.0f, 0.0f }, 30, 0u };
   write_instances(&ib, &l3, as_addr(cblas.h));
   cmd = begin();
   struct as tlas3 = build(cmd, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, &insts, NINST);
   submit(cmd);
   trace(tlas3.h, &l3, "TLAS over the compacted BLAS");

   /* --- 4. serialize -> deserialize, the BLAS moved ---------------------- */
   struct buf sblas = make_buffer(serial[0], VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
   cmd = begin();
   VkCopyAccelerationStructureToMemoryInfoKHR tm = {
      .sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_TO_MEMORY_INFO_KHR,
      .src = cblas.h, .dst.deviceAddress = buffer_addr(sblas.b),
      .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_SERIALIZE_KHR,
   };
   p_CmdCopyToMem(cmd, &tm);
   submit(cmd);
   uint64_t blas_bytes;
   memcpy(&blas_bytes, (uint8_t *)sblas.map + 40, 8);   /* deserialized size */
   struct as dblas = make_as(VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, blas_bytes);
   cmd = begin();
   VkCopyMemoryToAccelerationStructureInfoKHR fm = {
      .sType = VK_STRUCTURE_TYPE_COPY_MEMORY_TO_ACCELERATION_STRUCTURE_INFO_KHR,
      .src.deviceAddress = buffer_addr(sblas.b), .dst = dblas.h,
      .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_DESERIALIZE_KHR,
   };
   p_CmdCopyFromMem(cmd, &fm);
   submit(cmd);

   /* the TLAS over the compacted BLAS, serialized; its instance list (after
    * the header's 56 bytes) re-pointed at the deserialized BLAS */
   VkAccelerationStructureKHR one = tlas3.h;
   cmd = begin();
   vkCmdResetQueryPool(cmd, qp[1], 0, 1);
   p_CmdWriteProps(cmd, 1, &one, qtype[1], qp[1], 0);
   submit(cmd);
   uint64_t tlas_serial;
   CHECK(vkGetQueryPoolResults(dev, qp[1], 0, 1, 8, &tlas_serial, 8,
                               VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
   struct buf stlas = make_buffer(tlas_serial, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
   cmd = begin();
   tm.src = tlas3.h;
   tm.dst.deviceAddress = buffer_addr(stlas.b);
   p_CmdCopyToMem(cmd, &tm);
   submit(cmd);
   uint64_t count, tlas_bytes, inst0;
   memcpy(&tlas_bytes, (uint8_t *)stlas.map + 40, 8);
   memcpy(&count, (uint8_t *)stlas.map + 48, 8);
   memcpy(&inst0, (uint8_t *)stlas.map + 56, 8);
   if (count != NINST || inst0 != as_addr(cblas.h))
      FAIL("serialized TLAS: %llu instances, first names 0x%llx (expected %u, 0x%llx)",
           (unsigned long long)count, (unsigned long long)inst0, NINST,
           (unsigned long long)as_addr(cblas.h));
   for (uint32_t k = 0; k < NINST; k++) {
      const uint64_t a = as_addr(dblas.h);
      memcpy((uint8_t *)stlas.map + 56 + 8 * k, &a, 8);
   }
   struct as dtlas = make_as(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, tlas_bytes);
   cmd = begin();
   fm.src.deviceAddress = buffer_addr(stlas.b);
   fm.dst = dtlas.h;
   p_CmdCopyFromMem(cmd, &fm);
   barrier(cmd);
   /* nothing of the old BLAS is left to find */
   vkCmdFillBuffer(cmd, cblas.mem.b, 0, VK_WHOLE_SIZE, 0);
   submit(cmd);
   trace(dtlas.h, &l3, "deserialized");

   /* --- 5. an inactive instance 0 ---------------------------------------- */
   const struct layout l5 = { { 0.0f, 4.0f, 8.0f }, 40, 1u };
   write_instances(&ib, &l5, as_addr(dblas.h));
   cmd = begin();
   struct as tlas5 = build(cmd, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, &insts, NINST);
   submit(cmd);
   trace(tlas5.h, &l5, "inactive instance");

   one = tlas5.h;
   cmd = begin();
   vkCmdResetQueryPool(cmd, qp[1], 0, 1);
   p_CmdWriteProps(cmd, 1, &one, qtype[1], qp[1], 0);
   submit(cmd);
   CHECK(vkGetQueryPoolResults(dev, qp[1], 0, 1, 8, &tlas_serial, 8,
                               VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
   struct buf s5 = make_buffer(tlas_serial, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
   cmd = begin();
   tm.src = tlas5.h;
   tm.dst.deviceAddress = buffer_addr(s5.b);
   p_CmdCopyToMem(cmd, &tm);
   submit(cmd);
   memcpy(&tlas_bytes, (uint8_t *)s5.map + 40, 8);
   struct as dtlas5 = make_as(VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, tlas_bytes);
   cmd = begin();
   fm.src.deviceAddress = buffer_addr(s5.b);
   fm.dst = dtlas5.h;
   p_CmdCopyFromMem(cmd, &fm);
   submit(cmd);
   trace(dtlas5.h, &l5, "deserialized, inactive instance");

   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(inst, NULL);
   printf("PASSED\n");
   return 0;
}
