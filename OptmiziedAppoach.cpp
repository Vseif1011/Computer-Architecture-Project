#include <algorithm>
#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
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

int main() {

    int width, height, channels;

    unsigned char* img = stbi_load("image.jpg", &width, &height, &channels, 0);
    if (!img) return 1;

    int size = width * height * channels;

    vector<unsigned char> input(img, img + size);
    vector<unsigned char> temp(size);
    vector<unsigned char> output(size);

    omp_set_num_threads(10);

    auto start = chrono::steady_clock::now();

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

    auto end = chrono::steady_clock::now();

    cout << chrono::duration<double>(end-start).count() << "s\n";

    stbi_write_png("out.png", width, height, channels, output.data(), width*channels);
    stbi_write_png("small.png", width/2,height/2,channels,small.data(),(width/2) * channels);
    stbi_image_free(img);
    return 0;
}
