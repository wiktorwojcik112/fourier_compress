# Fourier Compress
This is my experiment where I tried to implement an image compression algorithm
based on Discrete Fourier Transform. It uses some additional tricks to reduce the
number of needed bytes.

On a test .bmp image it reduced the size from 16.8MB to 8.8MB.

# How does it work?
The most important is 2D DFT using which image is changed into the frequency domain.
From the frequency domain only 10% of the frequencies with the highest magnitudes
is kept.

This number is reduced even more by using DFT's symmetry property - if the input
is real valued then the result will be symmetric where opposite values are complex
conjugates of each other. Since both values are most likely going to be within these
10% since they have the same magnitude this means that only a half of these values
is needed since the rest can be calculated.

Finally, each channel's values are quantizeds so that the real and imaginary part
fit into 4 bytes (2 + 2).

# Usage
First you will need to install Pillow.
```bash
python -m venv venv
source venv/bin/activate
pip install pillow
```

Then to compress, type:
```bash
python compress.py -c <image path>
```
After a while it will create an <image_name>.imgx file which is the compressed
version.

To decompress and view the image use:
```bash
python compress.py -d <compressed image path>
```
The compressed image will be exported as .bmp.


