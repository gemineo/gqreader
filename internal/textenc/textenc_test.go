package textenc

import "testing"

func TestDecode(t *testing.T) {
	tests := []struct {
		name string
		raw  []byte
		want string
	}{
		{"ascii", []byte("http://example.com/"), "http://example.com/"},
		{"utf8", []byte("caf\xc3\xa9"), "café"},
		{"latin1 that is also short shift-jis", []byte("sexu\xe1l"), "sexuál"},
		{"latin1", []byte("Gr\xf6\xdfe"), "Größe"},
		{"half-width katakana", []byte("\xc3\xde\xbb\xde\xb2\xddQR\r\nhttp://d-qr.net/ex/"), "ﾃﾞｻﾞｲﾝQR\r\nhttp://d-qr.net/ex/"},
		{"kanji", []byte("\x93\xfa\x96\x7b\x8c\xea"), "日本語"},
		{"empty", nil, ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := Decode(tt.raw); got != tt.want {
				t.Errorf("Decode(% x) = %q, want %q", tt.raw, got, tt.want)
			}
		})
	}
}

func TestDecodeECI(t *testing.T) {
	tests := []struct {
		name string
		raw  []byte
		eci  int
		want string
	}{
		{"latin1 declared", []byte("\xc3\xa9"), ECIISO88591, "Ã©"},
		{"utf8 declared", []byte("\xc3\xa9"), ECIUTF8, "é"},
		{"shift-jis declared", []byte("\xb1\xb2"), ECIShiftJIS, "ｱｲ"},
		{"none", []byte("\x93\xfa\x96\x7b\x8c\xea"), 0, "日本語"},
		{"invalid utf8 declared", []byte("\xe9t\xe9"), ECIUTF8, "été"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := DecodeECI(tt.raw, tt.eci); got != tt.want {
				t.Errorf("DecodeECI(% x, %d) = %q, want %q", tt.raw, tt.eci, got, tt.want)
			}
		})
	}
}

func TestRepair(t *testing.T) {
	tests := []struct {
		name string
		in   string
		want string
	}{
		{"ascii", "hello", "hello"},
		{"shift-jis read as latin1", "ÃÞ»Þ²ÝQR", "ﾃﾞｻﾞｲﾝQR"},
		{"utf8 read as latin1", "cafÃ©", "café"},
		{"latin1 kept", "sexuál", "sexuál"},
		{"already decoded", "日本語", "日本語"},
		{"raw shift-jis bytes", "\x93\xfa\x96\x7b\x8c\xea", "日本語"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := Repair(tt.in); got != tt.want {
				t.Errorf("Repair(%q) = %q, want %q", tt.in, got, tt.want)
			}
		})
	}
}
