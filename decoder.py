import torch.nn as nn
import torch
import numpy as np


class fixed_watermark_decoder(nn.Module):
    def __init__(self, input_channel=3, num_bits=3, pstride=4):
        super(fixed_watermark_decoder, self).__init__()


        self.convs = nn.Sequential(
            nn.AvgPool2d(pstride),
            nn.Conv2d(input_channel, 160, kernel_size=(7, 7), stride=(2, 2)),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.InstanceNorm2d(160),
            nn.Conv2d(160, 320, kernel_size=(5, 5), stride=(2, 2)),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.InstanceNorm2d(320),
            nn.Conv2d(320, 640, kernel_size=(3, 3), stride=(2, 2)),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.fc = nn.Linear(640, num_bits, bias=None)

    def forward(self, input):
        output = self.convs(input)
        output = output.view(-1)
        output = self.fc(output)
        return output


