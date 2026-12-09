/*
 * Copyright © 2026  Vortex GPGPU
 * SPDX-License-Identifier: MIT
 *
 * Near-degenerate triangles must stay inside their own bounding box.
 *
 * Each triangle here has two vertices a thousandth of a pixel apart and a third
 * under a pixel away, at varying w: a sliver of almost no area, as the PowerVR
 * SDK Shadows scene has where a mesh repeats a vertex. Its homogeneous edge
 * equations are scaled by their largest coefficient before the Q15.16
 * conversion, so the short edge between the two close vertices keeps only a few
 * bits of direction; the two long edges are then nearly the same line facing
 * opposite ways, and once the short edge no longer closes the wedge between
 * them the coverage runs as a one-pixel-wide dotted line along their extension,
 * across the render target. (Shadows drew such a line from a staff's tip to the
 * left edge of the screen.)
 *
 * No sample outside a triangle's bounding box can be inside it, whatever the
 * precision of its edges. So every covered pixel must lie in the bounding box
 * [floor(min), ceil(max)) of some triangle of the draw; the test checks every
 * pixel of a 128x128 target against the union of those boxes. The first two
 * triangles are the Shadows ones (GnomeToy.pod node 7, faces 193 and 195, frame 0),
 * drawn through the app's own world and view-projection matrices in the app's
 * order, so the device rounds them as it did there. The rounding decides the
 * sign of their short edge, so the next eight are clip
 * coordinates found by running gfx_setup.h's setup_triangle on the host (the
 * device runs the same source, -ffp-contract=off) over random slivers: each
 * covers 4 to 7 pixels outside its box without the per-primitive scissor. The
 * rest are spread over the target with varied orientation and w.
 *
 * Run against lavapipe with GALLIUM_DRIVER=vortexpipe.
 */

#include <vulkan/vulkan.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define WIDTH   128u
#define HEIGHT  128u
#define FORMAT  VK_FORMAT_R8G8B8A8_UNORM
#define NTRI    64u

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

static VkShaderModule
load_module(VkDevice dev, const char *path)
{
   size_t sz = 0;
   uint32_t *spv = read_spirv(path, &sz);
   if (!spv) return VK_NULL_HANDLE;
   VkShaderModuleCreateInfo smci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = sz, .pCode = spv,
   };
   VkShaderModule sm = VK_NULL_HANDLE;
   if (vkCreateShaderModule(dev, &smci, NULL, &sm) != VK_SUCCESS)
      sm = VK_NULL_HANDLE;
   free(spv);
   return sm;
}

/* Screen position (pixels, y down) and w to a clip-space vertex. */
static void
clip_of(float sx, float sy, float w, float out[4])
{
   out[0] = (sx / (float)WIDTH * 2.0f - 1.0f) * w;
   out[1] = (sy / (float)HEIGHT * 2.0f - 1.0f) * w;
   out[2] = 0.5f * w;
   out[3] = w;
}

int
main(int argc, char **argv)
{
   const char *vs_path = (argc > 1) ? argv[1] : "rast_sliver.vert.spv";
   const char *fs_path = (argc > 2) ? argv[2] : "rast_sliver.frag.spv";

   /* --- the slivers, in screen space, and their boxes --------------- */
   float scr[NTRI][3][3];   /* x, y, w per vertex */
   float clip[NTRI][3][4];  /* what the vertex buffer holds */
   /* Shadows, GnomeToy.pod node 7 at frame 0: object-space vertices 124 121 120
    * (face 193) and 121 124 126 (face 195), drawn with the app's world (M) and
    * view-projection (VP) matrices, column-major. */
   static const float sh_obj[2][3][4] = {
      { { -0.0747833252f, 7.8750329f, -12.8576965f, 1.0f }, { -0.0753517151f, 7.87521696f, -12.8576965f, 1.0f },
        { 0.781604767f, 5.23798656f, -12.8576965f, 1.0f } },
      { { -0.0753517151f, 7.87521696f, -12.8576965f, 1.0f }, { -0.0747833252f, 7.8750329f, -12.8576965f, 1.0f },
        { -0.931606293f, 10.5114765f, -12.8576965f, 1.0f } },
   };
   static const float sh_M[16] = { 1, 0, 0, 0, 0, -1.1920929e-07f, 0.99999994f, 0, 0, -0.99999994f, -1.1920929e-07f, 0,
                                   32.2817078f, 36.8948669f, 1.90734863e-06f, 1 };
   static const float sh_VP[16] = { 1.51619971f, 0.167207882f, -0.235893369f, -0.235881582f,
                                    0, -1.43057418f, -0.41159448f, -0.411573917f,
                                    -0.406264544f, 0.624028265f, -0.880365968f, -0.88032198f,
                                    5.98787483e-06f, 2.8611443f, 149.896423f, 149.988937f };
   /* Found by the host search: 4..7 pixels outside the box each, unscissored. */
   static const float found[8][3][4] = {
      { { 47.3824196f, 100.889297f, 137.781357f, 137.867569f }, { 47.3800774f, 100.888435f, 137.781357f, 137.867569f }, { 47.1173096f, 101.176941f, 138.419678f, 138.505829f } },
      { { -51.554512f, -14.7670355f, 137.854355f, 137.940567f }, { -51.5564613f, -14.7655716f, 137.854355f, 137.940567f }, { -57.007206f, -9.85338116f, 134.983704f, 135.070206f } },
      { { 10.1720142f, 64.4812469f, 155.18808f, 155.272552f }, { 10.1732464f, 64.4805145f, 155.18808f, 155.272552f }, { 12.5386343f, 64.4281998f, 157.933151f, 158.017349f } },
      { { 45.7358894f, 52.4656181f, 118.794868f, 118.88298f }, { 45.7343254f, 52.4663124f, 118.794868f, 118.88298f }, { 50.1201057f, 49.9673347f, 117.939621f, 118.027817f } },
      { { 94.2337265f, -19.3887558f, 183.220917f, 183.302597f }, { 94.2341537f, -19.3893261f, 183.220917f, 183.302597f }, { 97.628952f, -23.830471f, 182.662033f, 182.743759f } },
      { { -1.59326994f, -1.43258274f, 129.257202f, 129.344269f }, { -1.59328413f, -1.43272567f, 129.257202f, 129.344269f }, { -3.9166646f, 4.85027504f, 131.626419f, 131.713257f } },
      { { 63.7850609f, -7.95087814f, 159.812195f, 159.89621f }, { 63.7864609f, -7.95162201f, 159.812195f, 159.89621f }, { 70.1648483f, -12.2133093f, 159.763489f, 159.847504f } },
      { { 113.213943f, 66.196991f, 159.782593f, 159.866608f }, { 113.214592f, 66.1957169f, 159.782593f, 159.866608f }, { 109.35894f, 65.8214111f, 158.879349f, 158.963455f } },
   };
   for (uint32_t t = 0; t < 10; t++)
      for (int k = 0; k < 3; k++) {
         float c[4];
         if (t < 2) {   /* the host's view of the app's transform, for the box only */
            float wp[4];
            for (int r = 0; r < 4; r++)
               wp[r] = sh_M[r] * sh_obj[t][k][0] + sh_M[4 + r] * sh_obj[t][k][1] +
                       sh_M[8 + r] * sh_obj[t][k][2] + sh_M[12 + r];
            for (int r = 0; r < 4; r++)
               c[r] = sh_VP[r] * wp[0] + sh_VP[4 + r] * wp[1] + sh_VP[8 + r] * wp[2] + sh_VP[12 + r] * wp[3];
            memcpy(clip[t][k], sh_obj[t][k], sizeof clip[t][k]);
         } else {
            memcpy(c, found[t - 2][k], sizeof c);
            memcpy(clip[t][k], c, sizeof clip[t][k]);
         }
         scr[t][k][0] = (c[0] / c[3] * 0.5f + 0.5f) * (float)WIDTH;
         scr[t][k][1] = (c[1] / c[3] * 0.5f + 0.5f) * (float)HEIGHT;
         scr[t][k][2] = c[3];
      }
   uint32_t rng = 7u;
   for (uint32_t t = 10; t < NTRI; t++) {
      rng = rng * 1664525u + 1013904223u;
      const float px = 8.0f + (float)(rng >> 8 & 0xffff) / 65535.0f * 112.0f;
      rng = rng * 1664525u + 1013904223u;
      const float py = 8.0f + (float)(rng >> 8 & 0xffff) / 65535.0f * 112.0f;
      const float ang = (float)t * 0.7853982f * 0.37f;
      const float w = 1.0f + (float)(t * 37u % 200u);
      const float ex = 0.87f * cosf(ang), ey = 0.87f * sinf(ang);
      scr[t][0][0] = px;              scr[t][0][1] = py;              scr[t][0][2] = w;
      scr[t][1][0] = px - 0.001f;     scr[t][1][1] = py + 0.0003f;    scr[t][1][2] = w;
      scr[t][2][0] = px + ex;         scr[t][2][1] = py + ey;         scr[t][2][2] = w * 1.018f;
      for (int k = 0; k < 3; k++)
         clip_of(scr[t][k][0], scr[t][k][1], scr[t][k][2], clip[t][k]);
   }
   static bool inbox[HEIGHT][WIDTH];
   for (uint32_t t = 0; t < NTRI; t++) {
      float l = scr[t][0][0], r = l, tp = scr[t][0][1], b = tp;
      for (int k = 1; k < 3; k++) {
         l = fminf(l, scr[t][k][0]); r = fmaxf(r, scr[t][k][0]);
         tp = fminf(tp, scr[t][k][1]); b = fmaxf(b, scr[t][k][1]);
      }
      for (int y = (int)floorf(tp); y < (int)ceilf(b); y++)
         for (int x = (int)floorf(l); x < (int)ceilf(r); x++)
            if (x >= 0 && y >= 0 && x < (int)WIDTH && y < (int)HEIGHT)
               inbox[y][x] = true;
   }

   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "vortexpipe-rast_sliver",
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

   VkShaderModule vs = load_module(dev, vs_path), fs = load_module(dev, fs_path);
   if (!vs || !fs) { fprintf(stderr, "FAILED: shader modules\n"); return 1; }

   /* --- vertex buffer ---------------------------------------------- */
   const VkDeviceSize vbytes = (VkDeviceSize)NTRI * 3 * 4 * sizeof(float);
   VkBufferCreateInfo vbci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = vbytes,
      .usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
   };
   VkBuffer vb;
   CHECK(vkCreateBuffer(dev, &vbci, NULL, &vb));
   VkMemoryRequirements vmr;
   vkGetBufferMemoryRequirements(dev, vb, &vmr);
   uint32_t hmt = find_mem(&mp, vmr.memoryTypeBits,
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   if (hmt == UINT32_MAX) { fprintf(stderr, "FAILED: no host memory\n"); return 1; }
   VkMemoryAllocateInfo vmai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = vmr.size, .memoryTypeIndex = hmt,
   };
   VkDeviceMemory vmem;
   CHECK(vkAllocateMemory(dev, &vmai, NULL, &vmem));
   CHECK(vkBindBufferMemory(dev, vb, vmem, 0));
   float *vp4;
   CHECK(vkMapMemory(dev, vmem, 0, vbytes, 0, (void **)&vp4));
   memcpy(vp4, clip, sizeof clip);
   vkUnmapMemory(dev, vmem);

   /* --- colour target ---------------------------------------------- */
   VkImageCreateInfo imci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D, .format = FORMAT,
      .extent = { WIDTH, HEIGHT, 1 }, .mipLevels = 1, .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   VkImage img;
   CHECK(vkCreateImage(dev, &imci, NULL, &img));
   VkMemoryRequirements imr;
   vkGetImageMemoryRequirements(dev, img, &imr);
   uint32_t imt = find_mem(&mp, imr.memoryTypeBits, 0);
   VkMemoryAllocateInfo imai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = imr.size, .memoryTypeIndex = imt,
   };
   VkDeviceMemory imem;
   CHECK(vkAllocateMemory(dev, &imai, NULL, &imem));
   CHECK(vkBindImageMemory(dev, img, imem, 0));
   VkImageViewCreateInfo ivci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = img, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = FORMAT,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
   };
   VkImageView view;
   CHECK(vkCreateImageView(dev, &ivci, NULL, &view));
   VkAttachmentDescription att = {
      .format = FORMAT, .samples = VK_SAMPLE_COUNT_1_BIT,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
      .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
   };
   VkAttachmentReference attref = { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
   VkSubpassDescription sub = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 1, .pColorAttachments = &attref,
   };
   VkRenderPassCreateInfo rpci = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 1, .pAttachments = &att, .subpassCount = 1, .pSubpasses = &sub,
   };
   VkRenderPass rp;
   CHECK(vkCreateRenderPass(dev, &rpci, NULL, &rp));
   VkFramebufferCreateInfo fbci = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, .renderPass = rp,
      .attachmentCount = 1, .pAttachments = &view, .width = WIDTH, .height = HEIGHT, .layers = 1,
   };
   VkFramebuffer fb;
   CHECK(vkCreateFramebuffer(dev, &fbci, NULL, &fb));
   VkPushConstantRange pcr = { VK_SHADER_STAGE_VERTEX_BIT, 0, 128 };
   VkPipelineLayoutCreateInfo plci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr,
   };
   VkPipelineLayout pl;
   CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &pl));
   VkPipelineShaderStageCreateInfo stages[2] = {
      { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main" },
      { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main" },
   };
   VkVertexInputBindingDescription vbd = { 0, 16, VK_VERTEX_INPUT_RATE_VERTEX };
   VkVertexInputAttributeDescription vad = { 0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0 };
   VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
      .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &vbd,
      .vertexAttributeDescriptionCount = 1, .pVertexAttributeDescriptions = &vad,
   };
   VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   VkViewport vpt = { 0, 0, (float)WIDTH, (float)HEIGHT, 0.0f, 1.0f };
   VkRect2D sc = { { 0, 0 }, { WIDTH, HEIGHT } };
   VkPipelineViewportStateCreateInfo vps = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1, .pViewports = &vpt, .scissorCount = 1, .pScissors = &sc,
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
   VkPipelineColorBlendAttachmentState cba = { .colorWriteMask = 0xf };
   VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1, .pAttachments = &cba,
   };
   VkGraphicsPipelineCreateInfo gpci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .stageCount = 2, .pStages = stages, .pVertexInputState = &vi,
      .pInputAssemblyState = &ia, .pViewportState = &vps, .pRasterizationState = &rs,
      .pMultisampleState = &ms, .pColorBlendState = &cb,
      .layout = pl, .renderPass = rp, .subpass = 0,
   };
   VkPipeline pipe;
   CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipe));

   const VkDeviceSize bytes = (VkDeviceSize)WIDTH * HEIGHT * 4;
   VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = bytes,
      .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   };
   VkBuffer rb;
   CHECK(vkCreateBuffer(dev, &bci, NULL, &rb));
   VkMemoryRequirements bmr;
   vkGetBufferMemoryRequirements(dev, rb, &bmr);
   VkMemoryAllocateInfo bmai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = bmr.size,
      .memoryTypeIndex = find_mem(&mp, bmr.memoryTypeBits,
         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
   };
   VkDeviceMemory bmem;
   CHECK(vkAllocateMemory(dev, &bmai, NULL, &bmem));
   CHECK(vkBindBufferMemory(dev, rb, bmem, 0));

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
   VkClearValue clear = { .color = { .float32 = { 0.0f, 0.0f, 0.0f, 0.0f } } };
   VkRenderPassBeginInfo rpbi = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, .renderPass = rp, .framebuffer = fb,
      .renderArea = { { 0, 0 }, { WIDTH, HEIGHT } }, .clearValueCount = 1, .pClearValues = &clear,
   };
   vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   VkDeviceSize zero = 0;
   vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &zero);
   /* The Shadows slivers through the app's matrices, the rest through identities. */
   float mats[32];
   memcpy(mats, sh_M, sizeof sh_M);
   memcpy(mats + 16, sh_VP, sizeof sh_VP);
   vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof mats, mats);
   vkCmdDraw(cmd, 2 * 3, 1, 0, 0);
   for (int i = 0; i < 32; i++)
      mats[i] = (i % 16) % 5 == 0 ? 1.0f : 0.0f;
   vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof mats, mats);
   vkCmdDraw(cmd, (NTRI - 2) * 3, 1, 2 * 3, 0);
   vkCmdEndRenderPass(cmd);
   VkBufferImageCopy region = {
      .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      .imageExtent = { WIDTH, HEIGHT, 1 },
   };
   vkCmdCopyImageToBuffer(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &region);
   CHECK(vkEndCommandBuffer(cmd));
   VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd,
   };
   CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
   CHECK(vkQueueWaitIdle(queue));

   uint8_t *px;
   CHECK(vkMapMemory(dev, bmem, 0, bytes, 0, (void **)&px));
   unsigned outside = 0, covered = 0, fx = 0, fy = 0;
   for (uint32_t y = 0; y < HEIGHT; y++)
      for (uint32_t x = 0; x < WIDTH; x++) {
         if (!px[(y * WIDTH + x) * 4]) continue;
         covered++;
         if (!inbox[y][x]) {
            if (!outside) { fx = x; fy = y; }
            outside++;
         }
      }
   vkUnmapMemory(dev, bmem);
   if (outside) {
      printf("FAILED (%u pixels covered outside every sliver's bounding box, first at (%u,%u); "
             "%u covered in all)\n", outside, fx, fy, covered);
      return 1;
   }

   vkDestroyCommandPool(dev, cp, NULL);
   vkFreeMemory(dev, bmem, NULL);
   vkDestroyBuffer(dev, rb, NULL);
   vkDestroyPipeline(dev, pipe, NULL);
   vkDestroyPipelineLayout(dev, pl, NULL);
   vkDestroyFramebuffer(dev, fb, NULL);
   vkDestroyRenderPass(dev, rp, NULL);
   vkDestroyImageView(dev, view, NULL);
   vkFreeMemory(dev, imem, NULL);
   vkDestroyImage(dev, img, NULL);
   vkFreeMemory(dev, vmem, NULL);
   vkDestroyBuffer(dev, vb, NULL);
   vkDestroyShaderModule(dev, vs, NULL);
   vkDestroyShaderModule(dev, fs, NULL);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(inst, NULL);
   printf("PASSED (rast_sliver: %u near-degenerate triangles, %u pixels covered, all inside "
          "their bounding boxes)\n", NTRI, covered);
   return 0;
}
