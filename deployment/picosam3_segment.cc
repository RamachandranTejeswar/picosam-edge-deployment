

#include <cstring>
#include <vector>

#include "libs/base/filesystem.h"
#include "libs/base/led.h"
#include "libs/camera/camera.h"
#include "libs/rpc/rpc_http_server.h"
#include "libs/tensorflow/utils.h"
#include "libs/tpu/edgetpu_manager.h"
#include "libs/tpu/edgetpu_op.h"
#include "third_party/freertos_kernel/include/FreeRTOS.h"
#include "third_party/freertos_kernel/include/task.h"
#include "third_party/mjson/src/mjson.h"
#include "third_party/tflite-micro/tensorflow/lite/micro/micro_error_reporter.h"
#include "third_party/tflite-micro/tensorflow/lite/micro/micro_interpreter.h"
#include "third_party/tflite-micro/tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "libs/base/timer.h"

namespace coralmicro {
namespace {

constexpr char kModelPath[] = "/models/baseline_tf_int8_edgetpu.tflite";
constexpr int kTensorArenaSize = 4 * 1024 * 1024;
STATIC_TENSOR_ARENA_IN_SDRAM(tensor_arena, kTensorArenaSize);

// Timing variables
static uint32_t last_inference_us = 0;

void SegmentFromCamera(struct jsonrpc_request* r) {
  auto* interpreter =
      static_cast<tflite::MicroInterpreter*>(r->ctx->response_cb_data);
  auto* input_tensor = interpreter->input_tensor(0);
  int model_height = input_tensor->dims->data[1];
  int model_width  = input_tensor->dims->data[2];

  std::vector<uint8_t> image(model_width * model_height *
                             CameraFormatBpp(CameraFormat::kRgb));
  CameraFrameFormat fmt{CameraFormat::kRgb,   CameraFilterMethod::kBilinear,
                        CameraRotation::k270, model_width,
                        model_height,         false,
                        image.data()};

  CameraTask::GetSingleton()->Trigger();
  bool ret = CameraTask::GetSingleton()->GetFrame({fmt});
  if (!ret) {
    jsonrpc_return_error(r, -1, "Failed to get image from camera.", nullptr);
    return;
  }

  // Normalize RGB [0,255] → INT8 using ImageNet mean/std
  auto* input_data = tflite::GetTensorData<int8_t>(input_tensor);
  const float input_scale = input_tensor->params.scale;
  const int   input_zp    = input_tensor->params.zero_point;
  const float mean[3] = {0.485f, 0.456f, 0.406f};
  const float std[3]  = {0.229f, 0.224f, 0.225f};

  for (int i = 0; i < model_height * model_width; i++) {
    for (int c = 0; c < 3; c++) {
      float pixel      = image[i * 3 + c] / 255.0f;
      float normalized = (pixel - mean[c]) / std[c];
      int   quantized  = static_cast<int>(normalized / input_scale + input_zp + 0.5f);
      quantized = std::max(-128, std::min(127, quantized));
      input_data[i * 3 + c] = static_cast<int8_t>(quantized);
    }
  }

  uint64_t t_start = coralmicro::TimerMicros();
  if (interpreter->Invoke() != kTfLiteOk) {
      jsonrpc_return_error(r, -1, "Invoke failed", nullptr);
      return;
  }
  uint64_t t_end = coralmicro::TimerMicros();
  last_inference_us = t_end - t_start;

  const TfLiteTensor* output_tensor = interpreter->output_tensor(0);
  const auto* output_data = tflite::GetTensorData<int8_t>(output_tensor);
  const int output_size = output_tensor->dims->data[1] *
                          output_tensor->dims->data[2] *
                          output_tensor->dims->data[3];

  std::vector<uint8_t> mask(output_size);
  const int out_zp = output_tensor->params.zero_point;
  for (int i = 0; i < output_size; i++) {
    mask[i] = (output_data[i] >= out_zp) ? 255 : 0;
  }

  // Return raw image bytes + mask + inference time
  jsonrpc_return_success(r,
      "{%Q:%d, %Q:%d, %Q:%V, %Q:%V, %Q:%lu}",
      "width",        model_width,
      "height",       model_height,
      "image",        image.size(), image.data(),
      "mask",         mask.size(),  mask.data(),
      "inference_us", last_inference_us);
}

void Main() {
  printf("PicoSAM3 Segmentation Example!\r\n");
  LedSet(Led::kStatus, true);

  // Load model from filesystem
  std::vector<uint8_t> model;
  if (!LfsReadFile(kModelPath, &model)) {
    printf("ERROR: Failed to load %s\r\n", kModelPath);
    return;
  }
  printf("Model loaded: %zu bytes\r\n", model.size());

  // Open Edge TPU
  auto tpu_context = EdgeTpuManager::GetSingleton()->OpenDevice();
  if (!tpu_context) {
    printf("ERROR: Failed to get EdgeTpu context\r\n");
    return;
  }
  printf("Edge TPU opened\r\n");

  // Op resolver — PicoSAM3 uses these ops (all mapped to Edge TPU)
  tflite::MicroErrorReporter error_reporter;
  tflite::MicroMutableOpResolver<5> resolver;
  resolver.AddConv2D();
  resolver.AddDepthwiseConv2D();
  resolver.AddAdd();
  resolver.AddResizeNearestNeighbor();
  resolver.AddCustom(kCustomOp, RegisterCustomOp());  // Edge TPU custom op

  tflite::MicroInterpreter interpreter(
      tflite::GetModel(model.data()), resolver,
      tensor_arena, kTensorArenaSize, &error_reporter);

  if (interpreter.AllocateTensors() != kTfLiteOk) {
    printf("ERROR: AllocateTensors() failed\r\n");
    return;
  }
  printf("Tensors allocated\r\n");

  // Print input/output tensor info
  auto* in  = interpreter.input_tensor(0);
  auto* out = interpreter.output_tensor(0);
  printf("Input:  [%d,%d,%d,%d] scale=%.6f zp=%ld\r\n",
         in->dims->data[0], in->dims->data[1],
         in->dims->data[2], in->dims->data[3],
         in->params.scale, in->params.zero_point);
  printf("Output: [%d,%d,%d,%d] scale=%.6f zp=%ld\r\n",
         out->dims->data[0], out->dims->data[1],
         out->dims->data[2], out->dims->data[3],
         out->params.scale, out->params.zero_point);

  // Start camera
  CameraTask::GetSingleton()->SetPower(true);
  CameraTask::GetSingleton()->Enable(CameraMode::kTrigger);
  printf("Camera started\r\n");

  // Start RPC server
  jsonrpc_init(nullptr, &interpreter);
  jsonrpc_export("segment_from_camera", SegmentFromCamera);
  UseHttpServer(new JsonRpcHttpServer);
  printf("PicoSAM3 RPC server ready!\r\n");

  vTaskSuspend(nullptr);
}

}  // namespace
}  // namespace coralmicro

extern "C" void app_main(void* param) {
  (void)param;
  coralmicro::Main();
  vTaskSuspend(nullptr);
}