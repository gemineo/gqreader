package imgprep

import (
	"fmt"
	"math"

	"gocv.io/x/gocv"
)

// SauvolaThreshold implements Sauvola's adaptive binarization method.
// This is particularly effective for degraded historical documents and
// images with variable illumination.
//
// The threshold is calculated locally as:
//
//	T(x,y) = mean(x,y) * (1 + k * (stddev(x,y)/R - 1))
//
// where R is typically 128 for 8-bit images.
//
// Reference: Sauvola, J., & Pietikäinen, M. (2000). Adaptive document image binarization.
type SauvolaThreshold struct {
	// WindowSize is the local neighbourhood size. Must be positive and odd.
	// Zero or negative values default to 15; even values are rounded up to the next odd number.
	WindowSize int
	// K is the sensitivity parameter. Increase toward 0.5 for noisy images.
	// Zero or negative values default to 0.2.
	K float64
	// R is the dynamic range of the standard deviation. Zero or negative values default to 128.
	R float64
}

func (s *SauvolaThreshold) Name() string {
	return fmt.Sprintf("sauvola_%d_%.2f", s.windowSize(), s.k())
}

func (s *SauvolaThreshold) windowSize() int {
	if s.WindowSize <= 0 {
		return 15
	}
	if s.WindowSize%2 == 0 {
		return s.WindowSize + 1
	}
	return s.WindowSize
}

func (s *SauvolaThreshold) k() float64 {
	if s.K <= 0 {
		return 0.2
	}
	return s.K
}

func (s *SauvolaThreshold) r() float64 {
	if s.R <= 0 {
		return 128.0
	}
	return s.R
}

func (s *SauvolaThreshold) Apply(src gocv.Mat) (gocv.Mat, error) {
	if src.Empty() {
		return gocv.Mat{}, fmt.Errorf("input image is empty")
	}

	// Ensure grayscale
	gray, release, err := asGray(src)
	if err != nil {
		return gocv.Mat{}, err
	}
	defer release()

	stats, err := computeLocalStats(gray, s.windowSize())
	if err != nil {
		return gocv.Mat{}, err
	}
	defer stats.close()
	pixels, mean, stddev, err := stats.data()
	if err != nil {
		return gocv.Mat{}, err
	}

	// Calculate Sauvola threshold: T = mean * (1 + k * (stddev/R - 1))
	// Rearranged: T = mean + mean * k * (stddev/R - 1)
	//           = mean + k * mean * stddev/R - k * mean
	//           = mean * (1 - k) + k * mean * stddev / R

	k := s.k()
	R := s.r()

	rows := gray.Rows()
	cols := gray.Cols()
	dst := gocv.NewMatWithSize(rows, cols, gocv.MatTypeCV8U)
	dstPtr, _ := dst.DataPtrUint8()

	// Apply threshold: dst = (src > threshold) ? 255 : 0
	for i := 0; i < rows*cols; i++ {
		m := float64(mean[i])
		sd := float64(stddev[i])
		threshold := m * (1.0 + k*(sd/R-1.0))
		if pixels[i] > float32(threshold) {
			dstPtr[i] = 255
		} else {
			dstPtr[i] = 0
		}
	}

	return dst, nil
}

// NiblackThreshold implements Niblack's adaptive binarization method.
// A precursor to Sauvola, simpler but can produce noisy results on clean backgrounds.
//
// The threshold is calculated locally as:
//
//	T(x,y) = mean(x,y) + k * stddev(x,y)
//
// where k is typically negative (-0.2) for document binarization.
type NiblackThreshold struct {
	// WindowSize is the local neighbourhood size. Must be positive and odd.
	// Zero or negative values default to 15; even values are rounded up to the next odd number.
	WindowSize int
	// K is the sensitivity parameter. Negative values are normal for document binarization.
	// Zero (the Go zero value) defaults to -0.2.
	K float64
}

func (n *NiblackThreshold) Name() string {
	return fmt.Sprintf("niblack_%d_%.2f", n.windowSize(), n.k())
}

func (n *NiblackThreshold) windowSize() int {
	if n.WindowSize <= 0 {
		return 15
	}
	if n.WindowSize%2 == 0 {
		return n.WindowSize + 1
	}
	return n.WindowSize
}

func (n *NiblackThreshold) k() float64 {
	if n.K == 0 {
		return -0.2
	}
	return n.K
}

func (n *NiblackThreshold) Apply(src gocv.Mat) (gocv.Mat, error) {
	if src.Empty() {
		return gocv.Mat{}, fmt.Errorf("input image is empty")
	}

	// Ensure grayscale
	gray, release, err := asGray(src)
	if err != nil {
		return gocv.Mat{}, err
	}
	defer release()

	stats, err := computeLocalStats(gray, n.windowSize())
	if err != nil {
		return gocv.Mat{}, err
	}
	defer stats.close()
	pixels, mean, stddev, err := stats.data()
	if err != nil {
		return gocv.Mat{}, err
	}

	// Niblack threshold: T = mean + k * stddev
	rows := gray.Rows()
	cols := gray.Cols()

	k := n.k()

	dst := gocv.NewMatWithSize(rows, cols, gocv.MatTypeCV8U)
	dstPtr, _ := dst.DataPtrUint8()

	for i := 0; i < rows*cols; i++ {
		threshold := float64(mean[i]) + k*float64(stddev[i])
		if float64(pixels[i]) > threshold {
			dstPtr[i] = 255
		} else {
			dstPtr[i] = 0
		}
	}

	return dst, nil
}

// WolfThreshold implements Wolf's adaptive binarization method.
// An improvement over Sauvola for images with very light or very dark backgrounds.
//
// The threshold is calculated as:
//
//	T(x,y) = mean(x,y) + k * (mean(x,y) - min_gray) * (stddev(x,y) / max_stddev - 1)
type WolfThreshold struct {
	// WindowSize is the local neighbourhood size. Must be positive and odd.
	// Zero or negative values default to 15; even values are rounded up to the next odd number.
	WindowSize int
	// K is the sensitivity parameter. Zero or negative values default to 0.5.
	K float64
}

func (w *WolfThreshold) Name() string {
	return fmt.Sprintf("wolf_%d_%.2f", w.windowSize(), w.k())
}

func (w *WolfThreshold) windowSize() int {
	if w.WindowSize <= 0 {
		return 15
	}
	if w.WindowSize%2 == 0 {
		return w.WindowSize + 1
	}
	return w.WindowSize
}

func (w *WolfThreshold) k() float64 {
	if w.K <= 0 {
		return 0.5
	}
	return w.K
}

func (w *WolfThreshold) Apply(src gocv.Mat) (gocv.Mat, error) {
	if src.Empty() {
		return gocv.Mat{}, fmt.Errorf("input image is empty")
	}

	// Ensure grayscale
	gray, release, err := asGray(src)
	if err != nil {
		return gocv.Mat{}, err
	}
	defer release()

	stats, err := computeLocalStats(gray, w.windowSize())
	if err != nil {
		return gocv.Mat{}, err
	}
	defer stats.close()
	pixels, mean, stddev, err := stats.data()
	if err != nil {
		return gocv.Mat{}, err
	}

	// Find global min gray and max stddev
	rows := gray.Rows()
	cols := gray.Cols()

	minGray := float64(math.MaxFloat32)
	maxStddev := float64(0)

	for i := 0; i < rows*cols; i++ {
		if float64(pixels[i]) < minGray {
			minGray = float64(pixels[i])
		}
		if float64(stddev[i]) > maxStddev {
			maxStddev = float64(stddev[i])
		}
	}

	if maxStddev < 1e-6 {
		maxStddev = 1.0 // Avoid division by zero
	}

	// Wolf threshold
	k := w.k()
	dst := gocv.NewMatWithSize(rows, cols, gocv.MatTypeCV8U)
	dstPtr, _ := dst.DataPtrUint8()

	for i := 0; i < rows*cols; i++ {
		m := float64(mean[i])
		sd := float64(stddev[i])
		threshold := m + k*(m-minGray)*(sd/maxStddev-1.0)

		if float64(pixels[i]) > threshold {
			dstPtr[i] = 255
		} else {
			dstPtr[i] = 0
		}
	}

	return dst, nil
}
