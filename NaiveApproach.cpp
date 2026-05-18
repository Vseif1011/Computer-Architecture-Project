#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <chrono>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

using namespace std;

int idx(int x, int y, int w, int c, int channels) {
    return (y * w + x) * channels + c;
}

int main() {

    int width, height, channels;

    unsigned char* img = stbi_load("image.jpg", &width, &height, &channels, 0);
    if (!img) return 1;

    int size = width * height * channels;

    vector<unsigned char> input(img, img + size);
    vector<unsigned char> output(size);

    vector<unsigned char> temp(size);

    auto start = chrono::steady_clock::now();

    for (int y = 2; y < height - 2; y++) {
        for (int x = 2; x < width - 2; x++) {
            for (int c = 0; c < channels; c++) {

                float sum = 0;

                for (int dy = -2; dy <= 2; dy++)
                    for (int dx = -2; dx <= 2; dx++)
                        sum += input[idx(x+dx, y+dy, width, c, channels)] * 0.04f;

                temp[idx(x,y,width,c,channels)] = (unsigned char)sum;
            }
        }
    }

    for (int y = 1; y < height - 1; y++) {
        for (int x = 1; x < width - 1; x++) {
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

                for (int dy = -1; dy <= 1; dy++) {
                    for (int dx = -1; dx <= 1; dx++) {
                        float neighbor = temp[idx(x+dx,y+dy,width,c,channels)];
                        float w = exp(-abs(neighbor - p) / 20.0f);
                        bilateral += neighbor * w;
                        wsum += w;
                    }
                }

                bilateral /= wsum;

                output[i] = (unsigned char)min(255.0f,
                    (edge + lap + contrast + bilateral) * 0.25f);
            }
        }
    }

    vector<int> hist(256,0);

    for (int i = 0; i < size; i++)
        hist[output[i]]++;

    vector<int> cdf(256,0);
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

    auto end = chrono::steady_clock::now();

    cout << chrono::duration<double>(end-start).count() << "s\n";

    stbi_write_png("out.png", width, height, channels, output.data(), width*channels);
    stbi_write_png("small.png", width/2,height/2,channels,small.data(),(width/2) * channels);
    stbi_image_free(img);
    return 0;
}
