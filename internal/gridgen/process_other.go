//go:build !unix

package gridgen

import (
	"fmt"
	"os/exec"
)

const nonblock = 0

func isolate(*exec.Cmd) error {
	return fmt.Errorf("generated grid training requires Unix process groups")
}
func terminate(*exec.Cmd)     {}
func peakRSS(*exec.Cmd) int64 { return 0 }
