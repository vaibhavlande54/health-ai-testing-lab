package main

import (
	"encoding/json"
	"fmt"
	"healthmodel/engine"
	"os"
)

type Entry struct {
	Scenario string
	Model    string
	Signals  []float64
	P        float64
}
type Scenario struct{ Models map[string]engine.Model }
type Bundle struct{ Scenarios map[string]Scenario }

func main() {
	if len(os.Args) != 3 {
		panic("model JSON and references required")
	}
	b, e := os.ReadFile(os.Args[1])
	if e != nil {
		panic(e)
	}
	var bundle Bundle
	if e = json.Unmarshal(b, &bundle); e != nil {
		panic(e)
	}
	b, e = os.ReadFile(os.Args[2])
	if e != nil {
		panic(e)
	}
	var refs []Entry
	if e = json.Unmarshal(b, &refs); e != nil {
		panic(e)
	}
	for _, r := range refs {
		p, e := engine.Predict(bundle.Scenarios[r.Scenario].Models[r.Model], r.Signals)
		if e != nil || p-r.P > 1e-10 || r.P-p > 1e-10 {
			panic(fmt.Sprintf("parity failure: %v %g %g %v", r, p, r.P, e))
		}
	}
	fmt.Println("Go native inference matches Python", len(refs), "cases")
}
