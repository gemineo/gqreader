package imgprep

import (
	"fmt"
	"image"

	"gocv.io/x/gocv"
)

// newMat allocates a Mat and fills it with op. If op fails, the Mat is
// released and the error is returned, prefixed with name.
func newMat(name string, op func(dst *gocv.Mat) error) (gocv.Mat, error) {
	dst := gocv.NewMat()
	if err := op(&dst); err != nil {
		dst.Close()
		return gocv.Mat{}, fmt.Errorf("%s: %w", name, err)
	}
	return dst, nil
}

// copyMat returns a copy of src owned by the caller.
func copyMat(src gocv.Mat) (gocv.Mat, error) {
	return newMat("copy", func(dst *gocv.Mat) error { return src.CopyTo(dst) })
}

// asGray returns src itself when it has a single channel, or a grayscale
// conversion of it. The caller must call release once done with the result.
func asGray(src gocv.Mat) (gray gocv.Mat, release func(), err error) {
	if src.Channels() == 1 {
		return src, func() {}, nil
	}
	gray, err = newMat("convert to grayscale", func(dst *gocv.Mat) error {
		return gocv.CvtColor(src, dst, gocv.ColorBGRToGray)
	})
	if err != nil {
		return gocv.Mat{}, nil, err
	}
	return gray, func() { gray.Close() }, nil
}

// localStats holds the per-pixel statistics that local thresholds are built
// from, as float32 Mats of the same size.
type localStats struct {
	pixels, mean, stddev gocv.Mat
}

func (s *localStats) close() {
	s.pixels.Close()
	s.mean.Close()
	s.stddev.Close()
}

// data returns the pixel, mean and standard deviation values, row by row.
// The slices are valid until close is called.
func (s *localStats) data() (pixels, mean, stddev []float32, err error) {
	if pixels, err = s.pixels.DataPtrFloat32(); err != nil {
		return nil, nil, nil, fmt.Errorf("read pixels: %w", err)
	}
	if mean, err = s.mean.DataPtrFloat32(); err != nil {
		return nil, nil, nil, fmt.Errorf("read local mean: %w", err)
	}
	if stddev, err = s.stddev.DataPtrFloat32(); err != nil {
		return nil, nil, nil, fmt.Errorf("read local standard deviation: %w", err)
	}
	return pixels, mean, stddev, nil
}

// computeLocalStats computes the mean and standard deviation of gray over a
// square window centred on each pixel, using box filters:
// stddev = sqrt(E[X²] - E[X]²).
func computeLocalStats(gray gocv.Mat, windowSize int) (*localStats, error) {
	s := &localStats{pixels: gocv.NewMat(), mean: gocv.NewMat(), stddev: gocv.NewMat()}
	squared, meanOfSquares := gocv.NewMat(), gocv.NewMat()
	defer squared.Close()
	defer meanOfSquares.Close()
	squareOfMean, variance := gocv.NewMat(), gocv.NewMat()
	defer squareOfMean.Close()
	defer variance.Close()

	depth := int(gocv.MatTypeCV32F)
	window := image.Pt(windowSize, windowSize)
	steps := []struct {
		name string
		run  func() error
	}{
		{"convert to float", func() error { return gray.ConvertTo(&s.pixels, gocv.MatTypeCV32F) }},
		{"local mean", func() error { return gocv.BoxFilter(s.pixels, &s.mean, depth, window) }},
		{"square pixels", func() error { return gocv.Multiply(s.pixels, s.pixels, &squared) }},
		{"local mean of squares", func() error { return gocv.BoxFilter(squared, &meanOfSquares, depth, window) }},
		{"square local mean", func() error { return gocv.Multiply(s.mean, s.mean, &squareOfMean) }},
		{"local variance", func() error { return gocv.Subtract(meanOfSquares, squareOfMean, &variance) }},
		{"local standard deviation", func() error { return gocv.Pow(variance, 0.5, &s.stddev) }},
	}
	for _, step := range steps {
		if err := step.run(); err != nil {
			s.close()
			return nil, fmt.Errorf("%s: %w", step.name, err)
		}
	}
	return s, nil
}
