#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <vector>

#include <omp.h>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

using namespace std;

#define BLOCK 32

inline int idx(int x, int y, int w, int c, int channels) {
    return (y * w + x) * channels + c;
}

static bool loadImage(vector<unsigned char> &data, int &width, int &height, int &channels, const char *path) {
    unsigned char *img = stbi_load(path, &width, &height, &channels, 0);
    if (!img) {
        return false;
    }
    int size = width * height * channels;
    data.assign(img, img + size);
    stbi_image_free(img);
    return true;
}

static void saveImage(const char *path, const vector<unsigned char> &data, int width, int height, int channels) {
    stbi_write_png(path, width, height, channels, data.data(), width * channels);
}

static void runNaive(const vector<unsigned char> &input, vector<unsigned char> &output, int width, int height, int channels) {
    int size = width * height * channels;
    vector<unsigned char> temp(size);
    output.assign(input.begin(), input.end());

    for (int y = 2; y < height - 2; y++) {
        for (int x = 2; x < width - 2; x++) {
            for (int c = 0; c < channels; c++) {
                float sum = 0;
                for (int dy = -2; dy <= 2; dy++)
                    for (int dx = -2; dx <= 2; dx++)
                        sum += input[idx(x+dx, y+dy, width, c, channels)] * 0.04f;
                temp[idx(x, y, width, c, channels)] = static_cast<unsigned char>(sum);
            }
        }
    }

    for (int y = 1; y < height - 1; y++) {
        for (int x = 1; x < width - 1; x++) {
            for (int c = 0; c < channels; c++) {
                int i = idx(x, y, width, c, channels);
                float p = temp[i];

                float gx =
                    -temp[idx(x-1,y-1,width,c,channels)] + temp[idx(x+1,y-1,width,c,channels)]
                    -2*temp[idx(x-1,y,width,c,channels)] + 2*temp[idx(x+1,y,width,c,channels)]
                    -temp[idx(x-1,y+1,width,c,channels)] + temp[idx(x+1,y+1,width,c,channels)];

                float gy =
                    -temp[idx(x-1,y-1,width,c,channels)] -2*temp[idx(x,y-1,width,c,channels)] -temp[idx(x+1,y-1,width,c,channels)]
                    +temp[idx(x-1,y+1,width,c,channels)] +2*temp[idx(x,y+1,width,c,channels)] +temp[idx(x+1,y+1,width,c,channels)];

                float edge = sqrt(gx*gx + gy*gy);

                float lap =
                    -4*p +
                    temp[idx(x-1,y,width,c,channels)] +
                    temp[idx(x+1,y,width,c,channels)] +
                    temp[idx(x,y-1,width,c,channels)] +
                    temp[idx(x,y+1,width,c,channels)];

                float contrast = (p - 128) * 1.3f + 128;

                float bilateral = 0;
                float wsum = 0;
                for (int dy = -1; dy <= 1; dy++) {
                    for (int dx = -1; dx <= 1; dx++) {
                        float neighbor = temp[idx(x+dx,y+dy,width,c,channels)];
                        float w = exp(-fabs(neighbor - p) / 20.0f);
                        bilateral += neighbor * w;
                        wsum += w;
                    }
                }
                bilateral /= wsum;

                float value = (edge + lap + contrast + bilateral) * 0.25f;
                value = min(255.0f, max(0.0f, value));
                output[i] = static_cast<unsigned char>(value);
            }
        }
    }

    vector<int> hist(256, 0);
    for (int i = 0; i < size; i++)
        hist[output[i]]++;

    vector<int> cdf(256, 0);
    cdf[0] = hist[0];
    for (int i = 1; i < 256; i++)
        cdf[i] = cdf[i-1] + hist[i];

    for (int i = 0; i < size; i++)
        output[i] = (cdf[output[i]] * 255) / size;

    vector<unsigned char> small((width/2)*(height/2)*channels);
    for (int y = 0; y < height/2; y++)
        for (int x = 0; x < width/2; x++)
            for (int c = 0; c < channels; c++)
                small[idx(x,y,width/2,c,channels)] =
                    input[idx(x*2,y*2,width,c,channels)];
}

static void runOptimized(const vector<unsigned char> &input, vector<unsigned char> &output, int width, int height, int channels) {
    int size = width * height * channels;
    vector<unsigned char> temp(size);
    output.assign(size, 0);

    #pragma omp parallel for collapse(2) schedule(static)
    for (int by = 2; by < height - 2; by += BLOCK)
        for (int bx = 2; bx < width - 2; bx += BLOCK)
            for (int y = by; y < min(by+BLOCK, height-2); y++)
                for (int x = bx; x < min(bx+BLOCK, width-2); x++)
                    #pragma omp simd
                    for (int c = 0; c < channels; c++) {
                        float sum = 0;
                        for (int dy = -2; dy <= 2; dy++) {
                            sum += input[idx(x-2,y+dy,width,c,channels)] * 0.04f;
                            sum += input[idx(x-1,y+dy,width,c,channels)] * 0.04f;
                            sum += input[idx(x+0,y+dy,width,c,channels)] * 0.04f;
                            sum += input[idx(x+1,y+dy,width,c,channels)] * 0.04f;
                            sum += input[idx(x+2,y+dy,width,c,channels)] * 0.04f;
                        }

                        temp[idx(x,y,width,c,channels)] = (unsigned char)sum;
                    }

    #pragma omp parallel for collapse(2) schedule(static)
    for (int by = 1; by < height - 1; by += BLOCK)
        for (int bx = 1; bx < width - 1; bx += BLOCK)
            for (int y = by; y < min(by+BLOCK, height-1); y++)
                for (int x = bx; x < min(bx+BLOCK, width-1); x++)
                    #pragma omp simd
                    for (int c = 0; c < channels; c++) {

                int i = idx(x,y,width,c,channels);
                float p = temp[i];

                float gx =
                    -temp[idx(x-1,y-1,width,c,channels)] + temp[idx(x+1,y-1,width,c,channels)]
                    -2*temp[idx(x-1,y,width,c,channels)] + 2*temp[idx(x+1,y,width,c,channels)]
                    -temp[idx(x-1,y+1,width,c,channels)] + temp[idx(x+1,y+1,width,c,channels)];

                float gy =
                    -temp[idx(x-1,y-1,width,c,channels)] -2*temp[idx(x,y-1,width,c,channels)] -temp[idx(x+1,y-1,width,c,channels)]
                    +temp[idx(x-1,y+1,width,c,channels)] +2*temp[idx(x,y+1,width,c,channels)] +temp[idx(x+1,y+1,width,c,channels)];

                float edge = sqrt(gx*gx + gy*gy);

                float lap =
                    -4*p +
                    temp[idx(x-1,y,width,c,channels)] +
                    temp[idx(x+1,y,width,c,channels)] +
                    temp[idx(x,y-1,width,c,channels)] +
                    temp[idx(x,y+1,width,c,channels)];

                float contrast = (p - 128) * 1.3f + 128;

                float bilateral = 0;
                float wsum = 0;
                float n00 = temp[idx(x-1,y-1,width,c,channels)];
                float w00 = exp(-fabs(n00 - p) / 20.0f);
                bilateral += n00 * w00; wsum += w00;

                float n01 = temp[idx(x,y-1,width,c,channels)];
                float w01 = exp(-fabs(n01 - p) / 20.0f);
                bilateral += n01 * w01; wsum += w01;

                float n02 = temp[idx(x+1,y-1,width,c,channels)];
                float w02 = exp(-fabs(n02 - p) / 20.0f);
                bilateral += n02 * w02; wsum += w02;

                float n10 = temp[idx(x-1,y,width,c,channels)];
                float w10 = exp(-fabs(n10 - p) / 20.0f);
                bilateral += n10 * w10; wsum += w10;

                float n11 = temp[idx(x,y,width,c,channels)];
                float w11 = exp(-fabs(n11 - p) / 20.0f);
                bilateral += n11 * w11; wsum += w11;

                float n12 = temp[idx(x+1,y,width,c,channels)];
                float w12 = exp(-fabs(n12 - p) / 20.0f);
                bilateral += n12 * w12; wsum += w12;

                float n20 = temp[idx(x-1,y+1,width,c,channels)];
                float w20 = exp(-fabs(n20 - p) / 20.0f);
                bilateral += n20 * w20; wsum += w20;

                float n21 = temp[idx(x,y+1,width,c,channels)];
                float w21 = exp(-fabs(n21 - p) / 20.0f);
                bilateral += n21 * w21; wsum += w21;

                float n22 = temp[idx(x+1,y+1,width,c,channels)];
                float w22 = exp(-fabs(n22 - p) / 20.0f);
                bilateral += n22 * w22; wsum += w22;
                bilateral /= wsum;

                output[i] = static_cast<unsigned char>(
                    min(255.0f, (edge + lap + contrast + bilateral) * 0.25f));
            }

    vector<int> hist(256, 0);

    #pragma omp parallel
    {
        int localHist[256] = {0};
        #pragma omp for nowait
        for (int i = 0; i < size; i++) {
            localHist[output[i]]++;
        }
        #pragma omp critical
        {
            for (int i = 0; i < 256; i++) {
                hist[i] += localHist[i];
            }
        }
    }

    vector<int> cdf(256, 0);
    cdf[0] = hist[0];
    for (int i = 1; i < 256; i++) {
        cdf[i] = cdf[i - 1] + hist[i];
    }

    #pragma omp parallel for
    for (int i = 0; i < size; i++) {
        output[i] = static_cast<unsigned char>((cdf[output[i]] * 255) / size);
    }

    vector<unsigned char> small((width/2)*(height/2)*channels);

    #pragma omp parallel for collapse(2)
    for (int y = 0; y < height/2; y++)
        for (int c = 0; c < channels; c++)
            for (int x = 0; x < width/2; x++)
                small[idx(x,y,width/2,c,channels)] =
                    input[idx(x*2,y*2,width,c,channels)];
}

static long long estimateOps(int width, int height, int channels) {
    long long blurPixels = static_cast<long long>(width - 4) * (height - 4) * channels;
    long long pipelinePixels = static_cast<long long>(width - 2) * (height - 2) * channels;
    long long blurOps = blurPixels * 25;
    long long sobelOps = pipelinePixels * 12;
    long long lapOps = pipelinePixels * 5;
    long long contrastOps = pipelinePixels * 3;
    long long bilateralOps = pipelinePixels * 9;
    long long edgeOps = pipelinePixels * 3;
    long long histOps = static_cast<long long>(width) * height * channels * 2;
    long long pyramidOps = static_cast<long long>(width / 2) * (height / 2) * channels;
    return blurOps + sobelOps + lapOps + contrastOps + bilateralOps + edgeOps + histOps + pyramidOps;
}

int main() {
    vector<unsigned char> input;
    int width = 0;
    int height = 0;
    int channels = 0;

    if (!loadImage(input, width, height, channels, "image.jpg")) {
        cout << "Failed to load image.jpg\n";
        return 1;
    }

    filesystem::create_directories("output");

    vector<unsigned char> naiveOut;
    vector<unsigned char> optOut;

    auto startNaive = chrono::high_resolution_clock::now();
    runNaive(input, naiveOut, width, height, channels);
    auto endNaive = chrono::high_resolution_clock::now();

    omp_set_num_threads(10);
    auto startOpt = chrono::high_resolution_clock::now();
    runOptimized(input, optOut, width, height, channels);
    auto endOpt = chrono::high_resolution_clock::now();

    double naiveMs = chrono::duration<double, milli>(endNaive - startNaive).count();
    double optMs = chrono::duration<double, milli>(endOpt - startOpt).count();
    double speedup = naiveMs / optMs;
    long long ops = estimateOps(width, height, channels);

    cout << "Naive Time: " << naiveMs << " ms\n";
    cout << "Optimized Time: " << optMs << " ms\n";
    cout << "Operations: " << ops << "\n";
    cout << "Speedup: " << speedup << " x\n";

    saveImage("output/naive_out.png", naiveOut, width, height, channels);
    saveImage("output/optimized_out.png", optOut, width, height, channels);

    return 0;
}
