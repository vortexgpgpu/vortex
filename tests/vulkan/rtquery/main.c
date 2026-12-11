/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * Ray-query test for the vortexpipe driver: a per-lane ray configuration.
 *
 * Builds two top-level acceleration structures over one triangle, each with
 * two instances that differ in placement, cull mask and opacity, then
 * dispatches a compute shader whose neighbouring invocations each choose
 * their own TLAS, cull mask and ray flags (see rtquery.comp). Every pixel is
 * checked against the host's own intersection of the same ray.
 */

#include <vulkan/vulkan.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define WIDTH   64u
#define HEIGHT  64u

#define CHECK(x) do {                                              \
   VkResult _r = (x);                                              \
   if (_r != VK_SUCCESS) {                                         \
      fprintf(stderr, "FAILED: %s -> VkResult %d\n", #x, (int)_r); \
      return 1;                                                    \
   }                                                               \
} while (0)

#define MISS_COLOR  0xff000000u

/* The instances: placement, mask, custom index, opacity. */
struct inst_desc {
   float tx, ty, tz;
   uint32_t mask;
   uint32_t custom;
   bool opaque;
};
static const struct inst_desc kInst[2][2] = {
   { { 0.0f, 0.0f, 0.0f,  0x01, 10, true  },
     { 0.3f, 0.0f, 0.25f, 0x02, 11, false } },
   { { -0.3f, 0.0f, 0.0f, 0x02, 20, true  },
     { 0.0f, -0.3f, 0.25f, 0x01, 21, false } },
};
static const float kVerts[3][3] = {
   { -0.5f, -0.5f, 0.0f },
   {  0.5f, -0.5f, 0.0f },
   {  0.0f,  0.5f, 0.0f },
};

/* Signed distance-like edge function of p against edge a->b. */
static float
edge(float ax, float ay, float bx, float by, float px, float py)
{
   return (bx - ax) * (py - ay) - (by - ay) * (px - ax);
}

/* The host's answer for pixel (x, y); false when the pixel lies too close to a
 * triangle edge for the two implementations to be expected to agree. */
static bool
oracle(uint32_t x, uint32_t y, uint32_t *color)
{
   float px = ((float)x + 0.5f) / WIDTH * 2.0f - 1.0f;
   float py = ((float)y + 0.5f) / HEIGHT * 2.0f - 1.0f;
   unsigned which = x & 1u;
   uint32_t cull = (x & 2u) ? 0x01u : 0xFFu;
   bool cull_opaque = (((x * 3u + y) >> 1) & 1u) != 0u;
   float best_t = 3.0f;
   *color = MISS_COLOR;
   for (unsigned i = 0; i < 2; i++) {
      const struct inst_desc *d = &kInst[which][i];
      float e[3];
      for (unsigned k = 0; k < 3; k++) {
         const float *a = kVerts[k], *b = kVerts[(k + 1) % 3];
         float ax = a[0] + d->tx, ay = a[1] + d->ty, bx = b[0] + d->tx, by = b[1] + d->ty;
         float len = sqrtf((bx - ax) * (bx - ax) + (by - ay) * (by - ay));
         e[k] = edge(ax, ay, bx, by, px, py) / len;
         if (fabsf(e[k]) < 1e-3f)
            return false;
      }
      bool inside = (e[0] > 0 && e[1] > 0 && e[2] > 0) || (e[0] < 0 && e[1] < 0 && e[2] < 0);
      if (!inside || !(d->mask & cull) || (cull_opaque && d->opaque))
         continue;
      float t = 1.0f - d->tz;
      if (t < best_t) {
         best_t = t;
         *color = 0xff000000u | (d->custom + 1u);
      }
   }
   return true;
}

static VkDevice dev = VK_NULL_HANDLE;
static VkPhysicalDeviceMemoryProperties memprops;

/* VK_KHR_acceleration_structure entry points are extension functions,
 * not in the loader's static exports -- resolve them at run time.
 * Buffer device address is core Vulkan 1.2, so it links directly. */
static PFN_vkCreateAccelerationStructureKHR         p_CreateAccelStruct;
static PFN_vkDestroyAccelerationStructureKHR        p_DestroyAccelStruct;
static PFN_vkGetAccelerationStructureBuildSizesKHR  p_GetAccelBuildSizes;
static PFN_vkCmdBuildAccelerationStructuresKHR      p_CmdBuildAccelStructs;
static PFN_vkGetAccelerationStructureDeviceAddressKHR p_GetAccelAddress;

static uint32_t
find_mem(uint32_t bits, VkMemoryPropertyFlags want)
{
   for (uint32_t i = 0; i < memprops.memoryTypeCount; i++)
      if ((bits & (1u << i)) &&
          (memprops.memoryTypes[i].propertyFlags & want) == want)
         return i;
   return UINT32_MAX;
}

/* a buffer + host-coherent, device-addressable memory; filled from src */
static bool
make_buffer(VkDeviceSize size, VkBufferUsageFlags usage, const void *src,
            VkBuffer *buf, VkDeviceMemory *mem)
{
   VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = size,
      .usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
   };
   if (vkCreateBuffer(dev, &bci, NULL, buf) != VK_SUCCESS)
      return false;
   VkMemoryRequirements mr;
   vkGetBufferMemoryRequirements(dev, *buf, &mr);
   uint32_t mt = find_mem(mr.memoryTypeBits,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   if (mt == UINT32_MAX)
      return false;
   VkMemoryAllocateFlagsInfo mafi = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &mafi, .allocationSize = mr.size, .memoryTypeIndex = mt,
   };
   if (vkAllocateMemory(dev, &mai, NULL, mem) != VK_SUCCESS)
      return false;
   vkBindBufferMemory(dev, *buf, *mem, 0);
   if (src) {
      void *p;
      if (vkMapMemory(dev, *mem, 0, size, 0, &p) != VK_SUCCESS)
         return false;
      memcpy(p, src, size);
      vkUnmapMemory(dev, *mem);
   }
   return true;
}

static VkDeviceAddress
buffer_addr(VkBuffer buf)
{
   VkBufferDeviceAddressInfo bdai = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = buf,
   };
   return vkGetBufferDeviceAddress(dev, &bdai);
}

/* Build one acceleration structure. `geom` + `prim_count` describe the
 * geometry; `type` is bottom- or top-level. Returns the AS handle and
 * records the build into `cmd`; the backing + scratch buffers leak
 * (a smoke test exits). */
static VkAccelerationStructureKHR
build_as(VkCommandBuffer cmd, VkAccelerationStructureTypeKHR type,
         const VkAccelerationStructureGeometryKHR *geom, uint32_t prim_count)
{
   VkAccelerationStructureBuildGeometryInfoKHR bgi = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = type,
      .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
      .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
      .geometryCount = 1, .pGeometries = geom,
   };
   VkAccelerationStructureBuildSizesInfoKHR sizes = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
   };
   p_GetAccelBuildSizes(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                        &bgi, &prim_count, &sizes);

   VkBuffer asbuf; VkDeviceMemory asmem;
   if (!make_buffer(sizes.accelerationStructureSize,
                    VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                    NULL, &asbuf, &asmem))
      return VK_NULL_HANDLE;

   VkAccelerationStructureCreateInfoKHR aci = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
      .buffer = asbuf, .size = sizes.accelerationStructureSize, .type = type,
   };
   VkAccelerationStructureKHR as;
   if (p_CreateAccelStruct(dev, &aci, NULL, &as) != VK_SUCCESS)
      return VK_NULL_HANDLE;

   VkBuffer scratch; VkDeviceMemory scratchmem;
   if (!make_buffer(sizes.buildScratchSize,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    NULL, &scratch, &scratchmem))
      return VK_NULL_HANDLE;

   bgi.dstAccelerationStructure  = as;
   bgi.scratchData.deviceAddress = buffer_addr(scratch);

   VkAccelerationStructureBuildRangeInfoKHR range = {
      .primitiveCount = prim_count,
   };
   const VkAccelerationStructureBuildRangeInfoKHR *pranges = &range;
   p_CmdBuildAccelStructs(cmd, 1, &bgi, &pranges);

   /* the next build / the shader reads this AS */
   VkMemoryBarrier mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
      .dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                       VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
   };
   vkCmdPipelineBarrier(cmd,
      VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      0, 1, &mb, 0, NULL, 0, NULL);
   return as;
}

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

int
main(int argc, char **argv)
{
   const char *spv_path = (argc > 1) ? argv[1] : "rtquery.comp.spv";

   /* --- instance --------------------------------------------------- */
   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "vortexpipe-rtquery",
      .apiVersion = VK_API_VERSION_1_2,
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
   vkGetPhysicalDeviceMemoryProperties(pd, &memprops);

   uint32_t nqf = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, NULL);
   VkQueueFamilyProperties *qfp = calloc(nqf, sizeof(*qfp));
   vkGetPhysicalDeviceQueueFamilyProperties(pd, &nqf, qfp);
   uint32_t qf = UINT32_MAX;
   for (uint32_t i = 0; i < nqf; i++)
      if (qfp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
   free(qfp);
   if (qf == UINT32_MAX) { fprintf(stderr, "FAILED: no compute queue\n"); return 1; }

   /* --- device: ray-query + acceleration-structure + BDA ---------- */
   const char *exts[] = {
      VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
      VK_KHR_RAY_QUERY_EXTENSION_NAME,
      VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
   };
   VkPhysicalDeviceRayQueryFeaturesKHR rqf = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
      .rayQuery = VK_TRUE,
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
   VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = qf, .queueCount = 1, .pQueuePriorities = &prio,
   };
   VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &bdaf,
      .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
      .enabledExtensionCount = 3, .ppEnabledExtensionNames = exts,
   };
   CHECK(vkCreateDevice(pd, &dci, NULL, &dev));
   VkQueue queue;
   vkGetDeviceQueue(dev, qf, 0, &queue);

   p_CreateAccelStruct = (PFN_vkCreateAccelerationStructureKHR)
      vkGetDeviceProcAddr(dev, "vkCreateAccelerationStructureKHR");
   p_DestroyAccelStruct = (PFN_vkDestroyAccelerationStructureKHR)
      vkGetDeviceProcAddr(dev, "vkDestroyAccelerationStructureKHR");
   p_GetAccelBuildSizes = (PFN_vkGetAccelerationStructureBuildSizesKHR)
      vkGetDeviceProcAddr(dev, "vkGetAccelerationStructureBuildSizesKHR");
   p_CmdBuildAccelStructs = (PFN_vkCmdBuildAccelerationStructuresKHR)
      vkGetDeviceProcAddr(dev, "vkCmdBuildAccelerationStructuresKHR");
   p_GetAccelAddress = (PFN_vkGetAccelerationStructureDeviceAddressKHR)
      vkGetDeviceProcAddr(dev, "vkGetAccelerationStructureDeviceAddressKHR");
   if (!p_CreateAccelStruct || !p_DestroyAccelStruct || !p_GetAccelBuildSizes ||
       !p_CmdBuildAccelStructs || !p_GetAccelAddress) {
      fprintf(stderr, "FAILED: acceleration-structure entry points "
              "unavailable (create=%p sizes=%p build=%p addr=%p)\n",
              (void *)p_CreateAccelStruct, (void *)p_GetAccelBuildSizes,
              (void *)p_CmdBuildAccelStructs, (void *)p_GetAccelAddress);
      return 1;
   }

   /* --- triangle geometry (one triangle in the z=0 plane) --------- */
   const uint32_t indices[3] = { 0, 1, 2 };
   VkBuffer vbuf, ibuf; VkDeviceMemory vmem, imem;
   if (!make_buffer(sizeof(kVerts),
          VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
          kVerts, &vbuf, &vmem) ||
       !make_buffer(sizeof(indices),
          VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
          indices, &ibuf, &imem)) {
      fprintf(stderr, "FAILED: geometry buffers\n"); return 1;
   }

   /* --- command buffer -------------------------------------------- */
   VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .queueFamilyIndex = qf,
   };
   VkCommandPool cp;
   CHECK(vkCreateCommandPool(dev, &cpci, NULL, &cp));
   VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = cp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cmd;
   CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));
   VkCommandBufferBeginInfo cbbi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   CHECK(vkBeginCommandBuffer(cmd, &cbbi));

   /* --- bottom-level AS (the triangle) ---------------------------- */
   VkAccelerationStructureGeometryKHR tri_geom = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .flags = 0,   /* opacity comes from each instance */
      .geometry.triangles = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
         .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
         .vertexData.deviceAddress = buffer_addr(vbuf),
         .vertexStride = 3 * sizeof(float),
         .maxVertex = 2,
         .indexType = VK_INDEX_TYPE_UINT32,
         .indexData.deviceAddress = buffer_addr(ibuf),
      },
   };
   VkAccelerationStructureKHR blas =
      build_as(cmd, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
               &tri_geom, 1);
   if (!blas) { fprintf(stderr, "FAILED: BLAS\n"); return 1; }

   /* --- two top-level ASes, two instances of the BLAS each -------- */
   VkAccelerationStructureDeviceAddressInfoKHR adai = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
      .accelerationStructure = blas,
   };
   VkAccelerationStructureKHR tlas[2];
   for (unsigned t = 0; t < 2; t++) {
      VkAccelerationStructureInstanceKHR instances[2];
      for (unsigned i = 0; i < 2; i++) {
         const struct inst_desc *d = &kInst[t][i];
         instances[i] = (VkAccelerationStructureInstanceKHR){
            .transform = {{ {1,0,0,d->tx}, {0,1,0,d->ty}, {0,0,1,d->tz} }},
            .instanceCustomIndex = d->custom,
            .mask = d->mask,
            .flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR |
                     (d->opaque ? VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR
                                : VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR),
            .accelerationStructureReference = p_GetAccelAddress(dev, &adai),
         };
      }
      VkBuffer instbuf; VkDeviceMemory instmem;
      if (!make_buffer(sizeof(instances),
             VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
             instances, &instbuf, &instmem)) {
         fprintf(stderr, "FAILED: instance buffer\n"); return 1;
      }
      VkAccelerationStructureGeometryKHR inst_geom = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
         .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
         .geometry.instances = {
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
            .arrayOfPointers = VK_FALSE,
            .data.deviceAddress = buffer_addr(instbuf),
         },
      };
      tlas[t] = build_as(cmd, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
                         &inst_geom, 2);
      if (!tlas[t]) { fprintf(stderr, "FAILED: TLAS\n"); return 1; }
   }

   /* --- output storage buffer ------------------------------------- */
   const VkDeviceSize obytes = (VkDeviceSize)WIDTH * HEIGHT * sizeof(uint32_t);
   VkBuffer obuf; VkDeviceMemory omem;
   if (!make_buffer(obytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    NULL, &obuf, &omem)) {
      fprintf(stderr, "FAILED: output buffer\n"); return 1;
   }

   /* --- compute pipeline ------------------------------------------ */
   size_t spv_size = 0;
   uint32_t *spv = read_spirv(spv_path, &spv_size);
   if (!spv) return 1;
   VkShaderModuleCreateInfo smci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = spv_size, .pCode = spv,
   };
   VkShaderModule sm;
   CHECK(vkCreateShaderModule(dev, &smci, NULL, &sm));
   free(spv);

   VkDescriptorSetLayoutBinding dslb[3] = {
      { .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
        .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
      { .binding = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
        .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
      { .binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
   };
   VkDescriptorSetLayoutCreateInfo dslci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 3, .pBindings = dslb,
   };
   VkDescriptorSetLayout dsl;
   CHECK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl));
   VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1, .pSetLayouts = &dsl,
   };
   VkPipelineLayout pl;
   CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &pl));

   const uint32_t dims[2] = { WIDTH, HEIGHT };
   VkSpecializationMapEntry sme[2] = {
      { 0, 0, sizeof(uint32_t) }, { 1, sizeof(uint32_t), sizeof(uint32_t) },
   };
   VkSpecializationInfo spec = {
      .mapEntryCount = 2, .pMapEntries = sme,
      .dataSize = sizeof(dims), .pData = dims,
   };
   VkComputePipelineCreateInfo cpc = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main",
         .pSpecializationInfo = &spec,
      },
      .layout = pl,
   };
   VkPipeline pipe;
   CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpc, NULL, &pipe));

   /* --- descriptor set (acceleration structure + output) ---------- */
   VkDescriptorPoolSize dps[2] = {
      { VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 2 },
      { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1 },
   };
   VkDescriptorPoolCreateInfo dpci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1, .poolSizeCount = 2, .pPoolSizes = dps,
   };
   VkDescriptorPool dp;
   CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dp));
   VkDescriptorSetAllocateInfo dsai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl,
   };
   VkDescriptorSet ds;
   CHECK(vkAllocateDescriptorSets(dev, &dsai, &ds));

   VkWriteDescriptorSetAccelerationStructureKHR was[2] = {
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
        .accelerationStructureCount = 1, .pAccelerationStructures = &tlas[0] },
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
        .accelerationStructureCount = 1, .pAccelerationStructures = &tlas[1] },
   };
   VkDescriptorBufferInfo dbi = { .buffer = obuf, .offset = 0, .range = obytes };
   VkWriteDescriptorSet wds[3] = {
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .pNext = &was[0],
        .dstSet = ds, .dstBinding = 0, .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR },
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .pNext = &was[1],
        .dstSet = ds, .dstBinding = 1, .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR },
      { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = ds, .dstBinding = 2, .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbi },
   };
   vkUpdateDescriptorSets(dev, 3, wds, 0, NULL);

   /* --- dispatch (after the AS builds, same command buffer) ------- */
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl,
                           0, 1, &ds, 0, NULL);
   vkCmdDispatch(cmd, WIDTH / 4, HEIGHT / 4, 1);
   CHECK(vkEndCommandBuffer(cmd));

   VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1, .pCommandBuffers = &cmd,
   };
   CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
   CHECK(vkQueueWaitIdle(queue));

   /* --- read back + verify ---------------------------------------- */
   uint32_t *px;
   CHECK(vkMapMemory(dev, omem, 0, obytes, 0, (void **)&px));
   unsigned checked = 0, hits = 0, bad = 0;
   for (uint32_t y = 0; y < HEIGHT; y++) {
      for (uint32_t x = 0; x < WIDTH; x++) {
         uint32_t want;
         if (!oracle(x, y, &want))
            continue;
         uint32_t got = px[y * WIDTH + x];
         checked++;
         hits += (want != MISS_COLOR);
         if (got != want) {
            if (bad < 8)
               printf("pixel (%u, %u): got 0x%08x, expected 0x%08x\n", x, y, got, want);
            bad++;
         }
      }
   }
   vkUnmapMemory(dev, omem);

   for (unsigned t = 0; t < 2; t++)
      p_DestroyAccelStruct(dev, tlas[t], NULL);
   p_DestroyAccelStruct(dev, blas, NULL);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(inst, NULL);

   if (bad != 0 || hits == 0) {
      printf("FAILED (%u of %u pixels wrong, %u expected hits)\n", bad, checked, hits);
      return 1;
   }
   printf("PASSED (per-lane ray query: %u pixels, %u hits)\n", checked, hits);
   return 0;
}
