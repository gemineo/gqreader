// Package textenc turns QR byte-mode payloads into Go strings.
//
// Without an ECI designator, a QR payload carries no character set: ISO
// 18004 names ISO-8859-1 as the default, but encoders commonly write UTF-8
// or, in Japan, Shift_JIS. Decode guesses the character set the way ZXing
// does (StringUtils.guessEncoding), which is also what rxing, and so
// QR3ader, uses.
package textenc

import (
	"unicode/utf8"

	"golang.org/x/text/encoding/japanese"
)

// ECI assignment numbers (AIM ECI specification).
const (
	ECIISO88591 = 3
	ECIShiftJIS = 20
	ECIUTF8     = 26
)

// Decode converts a payload with no ECI designator to a string, guessing
// its character set: UTF-8, Shift_JIS or ISO-8859-1.
func Decode(raw []byte) string {
	switch guess(raw) {
	case utf8Charset:
		return string(raw)
	case shiftJISCharset:
		if s, ok := fromShiftJIS(raw); ok {
			return s
		}
	}
	return fromLatin1(raw)
}

// DecodeECI converts a payload following its ECI designator; eci 0 (none)
// and designators without a dedicated decoder fall back to Decode.
func DecodeECI(raw []byte, eci int) string {
	switch eci {
	case ECIUTF8:
		if utf8.Valid(raw) {
			return string(raw)
		}
	case ECIISO88591:
		return fromLatin1(raw)
	case ECIShiftJIS:
		if s, ok := fromShiftJIS(raw); ok {
			return s
		}
	}
	return Decode(raw)
}

// Repair re-decodes the text of a decoder that converts payloads on its
// own. Invalid UTF-8 is taken as the raw payload. Text made only of
// characters up to U+00FF is taken as the payload read as ISO-8859-1, which
// OpenCV does for every byte-mode payload, and its bytes are decoded again.
// Any other text is returned unchanged: it already holds characters that
// ISO-8859-1 cannot encode.
func Repair(s string) string {
	if !utf8.ValidString(s) {
		return Decode([]byte(s))
	}
	raw := make([]byte, 0, len(s))
	high := false
	for _, r := range s {
		if r > 0xFF {
			return s
		}
		if r >= 0x80 {
			high = true
		}
		raw = append(raw, byte(r))
	}
	if !high {
		return s
	}
	return Decode(raw)
}

func fromLatin1(raw []byte) string {
	out := make([]rune, len(raw))
	for i, c := range raw {
		out[i] = rune(c)
	}
	return string(out)
}

func fromShiftJIS(raw []byte) (string, bool) {
	out, err := japanese.ShiftJIS.NewDecoder().Bytes(raw)
	if err != nil {
		return "", false
	}
	return string(out), true
}

type charset int

const (
	latin1Charset charset = iota
	shiftJISCharset
	utf8Charset
)

// guess ports ZXing's StringUtils.guessEncoding, with ISO-8859-1 as the
// final fallback instead of the platform encoding.
func guess(b []byte) charset {
	canBeLatin1, canBeShiftJIS, canBeUTF8 := true, true, true
	var utf8BytesLeft, utf8MultiByteChars int
	var sjisBytesLeft, sjisKatakanaChars, sjisCurKatakana, sjisCurDoubleBytes, sjisMaxKatakana, sjisMaxDoubleBytes int
	isoHighOther := 0
	utf8BOM := len(b) > 3 && b[0] == 0xEF && b[1] == 0xBB && b[2] == 0xBF

	for i := 0; i < len(b) && (canBeLatin1 || canBeShiftJIS || canBeUTF8); i++ {
		v := int(b[i])

		if canBeUTF8 {
			switch {
			case utf8BytesLeft > 0:
				if v&0x80 == 0 {
					canBeUTF8 = false
				} else {
					utf8BytesLeft--
				}
			case v&0x80 != 0:
				switch {
				case v&0x40 == 0:
					canBeUTF8 = false
				case v&0x20 == 0:
					utf8BytesLeft, utf8MultiByteChars = 1, utf8MultiByteChars+1
				case v&0x10 == 0:
					utf8BytesLeft, utf8MultiByteChars = 2, utf8MultiByteChars+1
				case v&0x08 == 0:
					utf8BytesLeft, utf8MultiByteChars = 3, utf8MultiByteChars+1
				default:
					canBeUTF8 = false
				}
			}
		}

		if canBeLatin1 {
			if v > 0x7F && v < 0xA0 {
				canBeLatin1 = false
			} else if v > 0x9F && (v < 0xC0 || v == 0xD7 || v == 0xF7) {
				isoHighOther++
			}
		}

		if canBeShiftJIS {
			switch {
			case sjisBytesLeft > 0:
				if v < 0x40 || v == 0x7F || v > 0xFC {
					canBeShiftJIS = false
				} else {
					sjisBytesLeft--
				}
			case v == 0x80 || v == 0xA0 || v > 0xEF:
				canBeShiftJIS = false
			case v > 0xA0 && v < 0xE0:
				sjisKatakanaChars++
				sjisCurDoubleBytes = 0
				sjisCurKatakana++
				sjisMaxKatakana = max(sjisMaxKatakana, sjisCurKatakana)
			case v > 0x7F:
				sjisBytesLeft++
				sjisCurKatakana = 0
				sjisCurDoubleBytes++
				sjisMaxDoubleBytes = max(sjisMaxDoubleBytes, sjisCurDoubleBytes)
			default:
				sjisCurKatakana, sjisCurDoubleBytes = 0, 0
			}
		}
	}
	if utf8BytesLeft > 0 || !utf8.Valid(b) {
		canBeUTF8 = false
	}
	if sjisBytesLeft > 0 {
		canBeShiftJIS = false
	}

	switch {
	case canBeUTF8 && (utf8BOM || utf8MultiByteChars > 0):
		return utf8Charset
	case canBeShiftJIS && (sjisMaxKatakana >= 3 || sjisMaxDoubleBytes >= 3):
		return shiftJISCharset
	case canBeLatin1 && canBeShiftJIS:
		// Short Japanese words and Latin-1 text are hard to tell apart:
		// exactly two katakana, or 10 % of bytes that would be uncommon
		// Latin-1 symbols, point to Shift_JIS.
		if (sjisMaxKatakana == 2 && sjisKatakanaChars == 2) || isoHighOther*10 >= len(b) {
			return shiftJISCharset
		}
		return latin1Charset
	case canBeLatin1:
		return latin1Charset
	case canBeShiftJIS:
		return shiftJISCharset
	case canBeUTF8:
		return utf8Charset
	}
	return latin1Charset
}
