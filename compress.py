import math
import cmath
from PIL import Image
import numpy as np
import sys
import struct

# Compression rate. It's the percent of the top frequencies that will be saved.
TOP_PERCENT = 0.7

def fft(a: list[complex], should_invert: bool, first=True):
    n = len(a)
    if n == 1:
        return a

    # First, we make sure that a's length is a power of two.
    if not (n > 0 and (n & (n - 1)) == 0) and first:
        p = 2**math.ceil(math.log(n, 2))
        while len(a) < p:
            a.append(0)

    n = len(a)

    a0 = fft(a[0::2], should_invert, False) 
    a1 = fft(a[1::2], should_invert, False)

    ang = 2 * math.pi / n * (1 if should_invert else -1)
    w = 1
    wn = cmath.cos(ang) + 1j * cmath.sin(ang)

    result = [0] * n
    for i in range (n//2):
        t = w * a1[i]

        result[i] = a0[i] + t
        result[i + n//2] = a0[i] - t

        if should_invert:
            result[i] /= 2
            result[i + n//2] /= 2

        w *= wn

    return result

if len(sys.argv) != 3:
    print('compress.py <mode> <file>')
    print('\nUsage:')
    print('  <mode> - "-d" for decompress, "-c" for compress')
    print('  <file> - path to an image file for compression or the compressed .imgx for decompression')
    exit(1)
    
mode = sys.argv[1]
file = sys.argv[2]

if mode == '-c':
    img = Image.open(file)
    img_arr = np.array(img)

    new_file = file.split('.')[0] + '.imgx'
    width = img_arr.shape[1]
    height = img_arr.shape[0]
    total = width * height

    print(f'[Init] File: {file}, width: {width}, height: {height}')
    print(f'[Compress] {TOP_PERCENT * 100}% of top frequencies will be kept')

    r, g, b = np.split(img_arr, 3, axis=2)

    r = list(r.flatten())
    g = list(g.flatten())
    b = list(b.flatten())

    print('[Compress] Calculating for R channel')
    r = fft(r, False)
    print('[Compress] Calculating for G channel')
    g = fft(g, False)
    print('[Compress] Calculating for B channel')
    b = fft(b, False)

    total_freqs = len(r)
    kept_freqs = math.ceil(total_freqs * TOP_PERCENT)

    r_kept = []
    r_n = 0
    g_kept = []
    g_n = 0
    b_kept = []
    b_n = 0

    print('[Compress] Selecting top frequencies')

    r_top_freqs = sorted(list(map(lambda c: abs(c), r)))[-kept_freqs:]
    g_top_freqs = sorted(list(map(lambda c: abs(c), g)))[-kept_freqs:]
    b_top_freqs = sorted(list(map(lambda c: abs(c), b)))[-kept_freqs:]

    r_range = (r_top_freqs[0], r_top_freqs[-1])
    g_range = (g_top_freqs[0], g_top_freqs[-1])
    b_range = (b_top_freqs[0], b_top_freqs[-1])

    for i, (cr, cg, cb) in enumerate(zip(r, g, b)):
        print(f'[Compress] Checking frequency {i}/{kept_freqs}', end='\r')
        if r_range[0] <= abs(cr) <= r_range[1] and r_n != kept_freqs:
            r_kept.append((i, cr))
            r_n += 1

        if g_range[0] <= abs(cg) <= g_range[1] and g_n != kept_freqs:
            g_kept.append((i, cg))
            g_n += 1

        if b_range[0] <= abs(cb) <= b_range[1] and b_n != kept_freqs:
            b_kept.append((i, cb))
            b_n += 1

        if r_n == kept_freqs and g_n == kept_freqs and b_n == kept_freqs:
            break
           
    print('\n[Compress] Saving file')

    with open(new_file, 'wb') as nf:
        nf.write(b'IMGX')
        nf.write(width.to_bytes(3, byteorder='little', signed=False))
        nf.write(height.to_bytes(3, byteorder='little', signed=False))
        nf.write(total_freqs.to_bytes(3, byteorder='little', signed=False))

        for i, c in r_kept + g_kept + b_kept:
            nf.write(i.to_bytes(3, byteorder='little', signed=False))
            c_bytes = struct.pack('<ff', c.real, c.imag)
            nf.write(c_bytes)

    print(f'Compressed file saved at {new_file}')
    exit(0)
elif mode == '-d':
    r = []
    g = []
    b = []

    width = 0
    height = 0
    original_size = 0

    new_file = file.split('.')[0] + '.bmp'

    with open(file, 'rb') as of:
        filetype = of.read(4).decode('utf-8')
        if filetype != 'IMGX':
            print('[Error] File is not a valid .IMGX file')
            exit(1)

        width = of.read(3)
        width = int.from_bytes(width, byteorder='little', signed=False)
        height = of.read(3)
        height = int.from_bytes(height, byteorder='little', signed=False)

        original_size = width * height

        total_freqs = of.read(3)
        total_freqs = int.from_bytes(total_freqs, byteorder='little', signed=False)

        r = [0 for i in range(total_freqs)]
        g = [0 for i in range(total_freqs)]
        b = [0 for i in range(total_freqs)]


        vals_n = math.ceil(total_freqs * TOP_PERCENT)

        print(f'[Init] File: {file}, width: {width}, height: {height}')
        print(f'[Decompress] Total frequencies: {total_freqs}')

        for j in range(3):
            for i in range(vals_n):
                idx = of.read(3)
                idx = int.from_bytes(idx, byteorder='little', signed=False)
                val = of.read(8)
                val = struct.unpack('<ff', val)
                val = complex(val[0], val[1])

                if j == 0:
                    r[idx] = val
                elif j == 1:
                    g[idx] = val
                else:
                    b[idx] = val

    print('[Decompress] Calculating for R channel')
    r = fft(r, True)[:original_size]
    print('[Decompress] Calculating for G channel')
    g = fft(g, True)[:original_size]
    print('[Decompress] Calculating for B channel')
    b = fft(b, True)[:original_size]

    r = np.clip(np.real(np.array(r)), 0, 255).astype(np.uint8).reshape((height, width))
    g = np.clip(np.real(np.array(g)), 0, 255).astype(np.uint8).reshape((height, width))
    b = np.clip(np.real(np.array(b)), 0, 255).astype(np.uint8).reshape((height, width))

    img_arr = np.dstack((r, g, b))
    pil_image = Image.fromarray(img_arr, mode='RGB')

    pil_image.save(new_file)
    print(f'Decompressed file saved at {new_file}')
    
    exit(0)
else:
    print(f'[Error] Invalid mode: {mode}')
    exit(1)
