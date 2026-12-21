package gridgen

import (
	"flag"
	"fmt"
	"os"
	"reflect"
	"slices"
	"strings"
	"testing"
)

var updateProtocol = flag.Bool("update-grid-protocol", false, "regenerate the documented grid worker fields")

func protocolFields(t reflect.Type) []string {
	var names []string
	for f := range t.Fields() {
		if f.Anonymous {
			names = append(names, protocolFields(f.Type)...)
			continue
		}
		names = append(names, "`"+f.Tag.Get("json")+"`")
	}
	return names
}

func TestProtocolReference(t *testing.T) {
	const path = "../../docs/generated-grids.md"
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	before, tail, ok := strings.Cut(string(raw), "<!-- generated: grid-worker -->")
	_, after, end := strings.Cut(tail, "<!-- end: grid-worker -->")
	if !ok || !end {
		t.Fatal("missing protocol table markers")
	}
	var b strings.Builder
	fmt.Fprintf(&b, "\n\nProtocol v%d. Control frame limit: %d bytes. Epoch limit: %d draws.\n\n", Version, maxControl, maxDraws)
	b.WriteString("| Object | JSON fields |\n|---|---|\n")
	for _, msg := range []struct {
		label string
		body  any
	}{
		{"Descriptor", descriptor{}}, {"Inventory", inventory{}}, {"Launcher", launcher{}},
		{"Host initialization", initMessage{}}, {"Worker ready", ready{}},
		{"Host batch", request{}}, {"Worker batch", response{}},
	} {
		fields := protocolFields(reflect.TypeOf(msg.body))
		if len(fields) == 0 || slices.Contains(fields, "``") {
			t.Fatal("missing protocol fields", msg.label)
		}
		fmt.Fprintf(&b, "| %s | %s |\n", msg.label, strings.Join(fields, ", "))
	}
	expected := before + "<!-- generated: grid-worker -->" + b.String() + "\n<!-- end: grid-worker -->" + after
	if *updateProtocol {
		if err = os.WriteFile(path, []byte(expected), 0644); err != nil {
			t.Fatal(err)
		}
	} else if expected != string(raw) {
		t.Fatal("stale generated grid protocol table; go test ./internal/gridgen -run TestProtocolReference -args -update-grid-protocol")
	}
}
