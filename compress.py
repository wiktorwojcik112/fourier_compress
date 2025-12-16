import math
import cmath
from PIL import Image
import numpy as np
import sys
import struct
import os

# Compression rate. It's the percent of the top frequencies that will be saved.
TOP_PERCENT = 0.1
QUANT = 32767 

def is_redundant(idx, p_H, p_W):
    row_idx = idx//p_W
    col_idx = idx % p_W

    if row_idx > p_H/2:
        return True
    
    if row_idx == p_H/2 and col_idx > p_W/2:
        return True

    return False


def pad2d(a):
    H, W = a.shape

    p_H = 2**math.ceil(math.log(H, 2))
    p_W = 2**math.ceil(math.log(W, 2))
    
    padded = np.pad(a, ((0, p_H - H), (0, p_W - W)), 'constant')

    return padded, p_H, p_W


def fft(a: list[complex], should_invert: bool):
    # We assume that it's already padded
    n = len(a)
    if n == 1:
        return a

    n = len(a)

    a0 = fft(a[0::2], should_invert) 
    a1 = fft(a[1::2], should_invert)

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

def fft2d(channel_2d, should_invert):
    H, W = channel_2d.shape

    result_rows = []
    for i in range(H):
        result_row = fft(list(channel_2d[i, :]), should_invert)
        result_rows.append(result_row)

    intermediate_array = np.array(result_rows)

    result_cols = []
    intermediate_transposed = intermediate_array.T

    for j in range(W):
        result_col = fft(list(intermediate_transposed[j, :]), should_invert)
        result_cols.append(result_col)

    freqs_array = np.array(result_cols).T

    return freqs_array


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

    r_2d, p_H, p_W = pad2d(img_arr[:, :, 0].astype(complex))
    g_2d, _, _ = pad2d(img_arr[:, :, 1].astype(complex))
    b_2d, _, _ = pad2d(img_arr[:, :, 2].astype(complex))

    print('[Compress] Calculating for R channel')
    r_freq = fft2d(r_2d, False)
    print('[Compress] Calculating for G channel')
    g_freq = fft2d(g_2d, False)
    print('[Compress] Calculating for B channel')
    b_freq = fft2d(b_2d, False)

    r = r_freq.flatten()
    g = g_freq.flatten()
    b = b_freq.flatten()

    total_freqs = p_H * p_W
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

        if is_redundant(i, p_H, p_W):
            continue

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
           
    
    r_max = np.max(np.abs(r_freq))
    g_max = np.max(np.abs(g_freq))
    b_max = np.max(np.abs(b_freq))

    r_len = r_n

    # Quantization factors
    r_qf = float(QUANT/r_max)
    g_qf = float(QUANT/g_max)
    b_qf = float(QUANT/b_max)

    print('\n[Compress] Saving file')

    with open(new_file, 'wb') as nf:
        nf.write(b'IMGX')
        nf.write(width.to_bytes(3, byteorder='little', signed=False))
        nf.write(height.to_bytes(3, byteorder='little', signed=False))
        nf.write(total_freqs.to_bytes(3, byteorder='little', signed=False))

        r_qfb = struct.pack('<f', r_qf)
        g_qfb = struct.pack('<f', g_qf)
        b_qfb = struct.pack('<f', b_qf)

        nf.write(r_qfb)
        nf.write(g_qfb)
        nf.write(b_qfb)

        r_dc = r[0]
        g_dc = g[0]
        b_dc = b[0]

        rgb_dcb = struct.pack('<ffffff', r_dc.real, r_dc.imag, g_dc.real, g_dc.imag, b_dc.real, b_dc.imag)
        nf.write(rgb_dcb)

        qf = r_qf
        for idx, (i, c) in enumerate(r_kept + g_kept + b_kept):
            if r_len <= idx < 2*r_len:
                qf = g_qf
            elif 2*r_len <= idx:
                qf = b_qf

            nf.write(i.to_bytes(3, byteorder='little', signed=False))
            c_bytes = struct.pack('<hh', int(c.real*qf), int(c.imag*qf))
            nf.write(c_bytes)

    print(f'Compressed file saved at {new_file}')
    exit(0)
elif mode == '-d':
    r = []
    g = []
    b = []
    
    r_dc = 0
    g_dc = 0
    b_dc = 0

    width = 0
    height = 0
    original_size = 0

    new_file = file.split('.')[0] + '.bmp'

    file_size = os.path.getsize(file)

    with open(file, 'rb') as of:
        filetype = of.read(4).decode('utf-8')
        if filetype != 'IMGX':
            print('[Error] File is not a valid .imgx file')
            exit(1)

        width = of.read(3)
        width = int.from_bytes(width, byteorder='little', signed=False)
        height = of.read(3)
        height = int.from_bytes(height, byteorder='little', signed=False)

        original_size = width * height

        total_freqs = of.read(3)
        total_freqs = int.from_bytes(total_freqs, byteorder='little', signed=False)

        r_qf = of.read(4)
        g_qf = of.read(4)
        b_qf = of.read(4)
        
        r_qf = struct.unpack('<f', r_qf)[0]
        g_qf = struct.unpack('<f', g_qf)[0]
        b_qf = struct.unpack('<f', b_qf)[0]

        p_W = 2**math.ceil(math.log(width, 2)) 
        p_H = total_freqs//p_W

        r_freq = np.zeros((p_H, p_W), dtype=complex)
        g_freq = np.zeros((p_H, p_W), dtype=complex)
        b_freq = np.zeros((p_H, p_W), dtype=complex)

        dcb = of.read(24) 
        dc = struct.unpack('<ffffff', dcb)

        r_dc = complex(dc[0], dc[1])
        g_dc = complex(dc[2], dc[3])
        b_dc = complex(dc[4], dc[5])

        # 7 - number of bytes per coefficient (3 for index, 4 for data)
        # 3 - number of channels
        vals_n = (file_size - 4 - 3 - 3 - 3 - 4 - 4 - 4 - 24)//7//3

        print(f'[Init] File: {file}, width: {width}, height: {height}')
        print(f'[Decompress] Total frequencies: {total_freqs}')

        for j in range(3):
            print(f'[Decompress] Reading channel number {j}')

            for i in range(vals_n):
                idx = of.read(3)
                idx = int.from_bytes(idx, byteorder='little', signed=False)

                row_idx = idx//p_W
                col_idx = idx % p_W

                conj_row_idx = (p_H - row_idx) % p_H
                conj_col_idx = (p_W - col_idx) % p_W

                val = of.read(4)
                val = struct.unpack('<hh', val)

                if j == 0:
                    val = complex(val[0]/r_qf, val[1]/r_qf)

                    r_freq[row_idx, col_idx] = val

                    if r_freq[conj_row_idx, conj_col_idx] == 0:
                        r_freq[conj_row_idx, conj_col_idx] = val.conjugate()
                elif j == 1:
                    val = complex(val[0]/g_qf, val[1]/g_qf)

                    g_freq[row_idx, col_idx] = val

                    if g_freq[conj_row_idx, conj_col_idx] == 0:
                        g_freq[conj_row_idx, conj_col_idx] = val.conjugate()
                else:
                    val = complex(val[0]/b_qf, val[1]/b_qf)

                    b_freq[row_idx, col_idx] = val

                    if b_freq[conj_row_idx, conj_col_idx] == 0:
                        b_freq[conj_row_idx, conj_col_idx] = val.conjugate()

    r_freq[0, 0] = r_dc
    g_freq[0, 0] = g_dc
    b_freq[0, 0] = b_dc

    print(f'[Decompress] red DC term magnitude: {np.abs(r_freq[0, 0])}')
    print(f'[Decompress] green DC term magnitude: {np.abs(g_freq[0, 0])}')
    print(f'[Decompress] blue DC term magnitude: {np.abs(b_freq[0, 0])}')

    print('[Decompress] Calculating for R channel')
    r_decalc = fft2d(r_freq, True)
    print('[Decompress] Calculating for G channel')
    g_decalc = fft2d(g_freq, True)
    print('[Decompress] Calculating for B channel')
    b_decalc = fft2d(b_freq, True)

    r = r_decalc[:height, :width]
    g = g_decalc[:height, :width]
    b = b_decalc[:height, :width]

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
