package qrdecode

// ZBar decoder: wraps libzbar for fast QR code scanning.
//
// Compared to OpenCV QRCodeDetector, zbar uses a lighter-weight algorithm
// that is typically 3-5× faster on single-crop decoding.
// It also matches the decoder used by Python QReader (pyzbar wraps the same libzbar).
//
// Build requirements:
//   macOS: brew install zbar
//   Linux: apt-get install libzbar-dev   (Debian/Ubuntu)
//          dnf install zbar-devel        (Fedora/RHEL)

/*
#cgo pkg-config: zbar

#include <zbar.h>
#include <stdlib.h>

// zbarFourcc builds a FourCC code from four ASCII bytes.
// Equivalent to Python's ZBAR_FORMAT_Y800 / 'Y800'.
static unsigned long zbarFourcc(unsigned char a, unsigned char b,
                                unsigned char c, unsigned char d) {
    return ((unsigned long)a)        |
           ((unsigned long)b << 8)  |
           ((unsigned long)c << 16) |
           ((unsigned long)d << 24);
}
*/
import "C"

import (
	"fmt"
	"unsafe"

	"gocv.io/x/gocv"

	"github.com/gemineo/gqreader/internal/textenc"
)

// ZBarDecoder implements Decoder using the libzbar image scanner.
//
// ZBar is typically 3-5× faster than OpenCV QRCodeDetector on single-crop
// decoding and is the library used by Python QReader (via pyzbar).
//
// Each ZBarDecoder instance is NOT safe for concurrent use.
// The QReader pipeline creates a new instance per goroutine via DecoderFactory.
//
// # Character sets
//
// ZBar's own conversion of byte-mode payloads guesses the character set
// badly: Latin-1 text such as "sexuál" (0xE1 0x6C) and half-width katakana
// come out as Chinese. The scanner therefore runs in binary mode and the raw
// bytes are decoded by internal/textenc, which guesses UTF-8, Shift_JIS or
// ISO-8859-1 as ZXing does.
type ZBarDecoder struct {
	scanner *C.zbar_image_scanner_t
}

// NewZBarDecoder creates a ZBarDecoder configured for QR Code scanning only.
// Returns an error if libzbar is not available.
func NewZBarDecoder() (*ZBarDecoder, error) {
	scanner := C.zbar_image_scanner_create()
	if scanner == nil {
		return nil, fmt.Errorf("zbar_image_scanner_create failed")
	}

	// Disable all symbol types, then enable QR Code only.
	C.zbar_image_scanner_set_config(scanner, C.ZBAR_NONE, C.ZBAR_CFG_ENABLE, 0)
	C.zbar_image_scanner_set_config(scanner, C.ZBAR_QRCODE, C.ZBAR_CFG_ENABLE, 1)
	// Return the raw payload bytes: ZBar's own character set guess reads
	// Latin-1 and half-width katakana as Chinese; textenc decodes them.
	C.zbar_image_scanner_set_config(scanner, C.ZBAR_QRCODE, C.ZBAR_CFG_BINARY, 1)

	return &ZBarDecoder{scanner: scanner}, nil
}

// Decode scans img for QR codes using libzbar.
// The input may be color (BGR) or grayscale; color images are converted internally.
func (d *ZBarDecoder) Decode(img gocv.Mat) ([]DecodedQR, error) {
	if img.Empty() {
		return nil, nil
	}

	// ZBar requires Y800 (8-bit grayscale) input.
	var gray gocv.Mat
	var ownGray bool
	if img.Channels() == 1 {
		gray = img
	} else {
		gray = gocv.NewMat()
		ownGray = true
		if err := gocv.CvtColor(img, &gray, gocv.ColorBGRToGray); err != nil {
			gray.Close()
			return nil, fmt.Errorf("converting to grayscale: %w", err)
		}
	}
	// gray is valid until we return; zbar image is destroyed before gray is closed.

	width := gray.Cols()
	height := gray.Rows()

	dataPtr, err := gray.DataPtrUint8()
	if err != nil {
		if ownGray {
			gray.Close()
		}
		return nil, fmt.Errorf("getting image data: %w", err)
	}

	// Build a zbar image borrowing the Mat's pixel buffer (no copy).
	zimg := C.zbar_image_create()
	C.zbar_image_set_format(zimg, C.zbarFourcc('Y', '8', '0', '0'))
	C.zbar_image_set_size(zimg, C.uint(width), C.uint(height))
	// NULL cleanup fn: zbar does not own or free the data pointer.
	C.zbar_image_set_data(zimg, unsafe.Pointer(&dataPtr[0]),
		C.ulong(width*height), nil)

	n := C.zbar_scan_image(d.scanner, zimg)

	var results []DecodedQR
	if n > 0 {
		sym := C.zbar_image_first_symbol(zimg)
		for sym != nil {
			if C.zbar_symbol_get_type(sym) == C.ZBAR_QRCODE {
				// Use the explicit length: payloads may contain NUL bytes,
				// which C.GoString would truncate at.
				n := C.zbar_symbol_get_data_length(sym)
				content := textenc.Decode(C.GoBytes(unsafe.Pointer(C.zbar_symbol_get_data(sym)), C.int(n)))
				if content != "" {
					results = append(results, DecodedQR{Content: content})
				}
			}
			sym = C.zbar_symbol_next(sym)
		}
	}

	// Destroy zbar image before releasing the gray Mat.
	C.zbar_image_destroy(zimg)
	if ownGray {
		gray.Close()
	}

	return results, nil
}

// Close releases the zbar image scanner.
func (d *ZBarDecoder) Close() error {
	if d.scanner != nil {
		C.zbar_image_scanner_destroy(d.scanner)
		d.scanner = nil
	}
	return nil
}
