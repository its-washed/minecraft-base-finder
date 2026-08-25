#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "detector.h"
#include "basefinder.h"
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

static void usage(const char* prog) {
    printf("usage: %s <image> [options]\n", prog);
    printf("options:\n");
    printf("  -b <size>   block size in pixels (default 16)\n");
    printf("  -f <fov>    camera fov in degrees (default 70)\n");
    printf("  -v          verbose output\n");
    printf("  -o <file>   output json\n");
}

int main(int argc, char** argv) {
    if (argc < 2) {
        usage(argv[0]);
        return 1;
    }

    int block_size = 16;
    float fov = 70.0f;
    bool verbose = false;
    std::string output;
    std::vector<std::string> images;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-b") == 0 && i + 1 < argc) {
            block_size = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-f") == 0 && i + 1 < argc) {
            fov = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "-v") == 0) {
            verbose = true;
        } else if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) {
            output = argv[++i];
        } else if (argv[i][0] != '-') {
            images.push_back(argv[i]);
        }
    }

    if (images.empty()) {
        printf("no images specified\n");
        usage(argv[0]);
        return 1;
    }

    printf("MC Base Finder (C++/CUDA)\n\n");

    Detector det;
    BaseFinder finder;

    for (auto& img : images) {
        printf("processing: %s\n", img.c_str());

        auto blocks = det.detect(img.c_str(), block_size);

        if (verbose) {
            printf("\n  detected blocks:\n");
            for (auto& b : blocks) {
                printf("    [%s] face=%s pos=(%d,%d) conf=%.2f\n",
                       block_name(b.type), face_name(b.face), b.x, b.y, b.confidence);
            }
        }

        int w = 0, h = 0;
        int ch;
        unsigned char* data = stbi_load(img.c_str(), &w, &h, &ch, 3);
        if (data) stbi_image_free(data);

        auto bases = finder.find(blocks, w, h, fov);

        if (!output.empty()) {
            FILE* f = fopen(output.c_str(), "w");
            if (f) {
                fprintf(f, "{\"image\":\"%s\",\"blocks\":%d,\"bases\":[\n",
                        img.c_str(), (int)blocks.size());
                for (int i = 0; i < (int)bases.size(); i++) {
                    auto& b = bases[i];
                    fprintf(f, "  {\"x\":%d,\"z\":%d,\"y_lo\":%d,\"y_hi\":%d,"
                            "\"conf\":%.3f,\"facing\":\"%s\"}%s\n",
                            b.x, b.z, b.y_lo, b.y_hi, b.confidence,
                            cardinal_name(b.facing), i < (int)bases.size()-1 ? "," : "");
                }
                fprintf(f, "]}\n");
                fclose(f);
                printf("saved: %s\n", output.c_str());
            }
        }

        printf("\n");
    }

    return 0;
}
