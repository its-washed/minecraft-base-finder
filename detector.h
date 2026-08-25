
#pragma once
#include "blockdefs.h"
#include <vector>

class GpuAccel;

class Detector {
public:
    Detector();
    ~Detector();
    std::vector<DetectedBlock> detect(const char* image_path, int block_size);
    std::vector<DetectedBlock> detect_from_rgb(const unsigned char* rgb, int w, int h, int block_size);

private:
    GpuAccel* gpu;
    std::vector<DetectedBlock> candidates;

    void process_region(int bx, int by, int bw, int bh, int img_w, int img_h);
    FaceDir determine_face(const unsigned char* rgb, int img_w, int bx, int by, int bw, int bh,
                           BlockType type);
};
