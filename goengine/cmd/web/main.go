//go:build js && wasm

package main

import (
	"encoding/json"
	"healthmodel/engine"
	"syscall/js"
)

type request struct {
	Model     engine.Model `json:"model"`
	Signals   []float64    `json:"signals"`
	Labels    []int        `json:"labels"`
	Scores    []float64    `json:"scores"`
	Threshold float64      `json:"threshold"`
}

func response(value interface{}, err error) string {
	var x interface{}
	if err != nil {
		x = map[string]string{"error": err.Error()}
	} else {
		x = map[string]interface{}{"value": value}
	}
	b, _ := json.Marshal(x)
	return string(b)
}
func call(isPredict bool) js.Func {
	return js.FuncOf(func(_ js.Value, args []js.Value) interface{} {
		if len(args) != 1 {
			return "{\"error\":\"expected one input\"}"
		}
		var r request
		if err := json.Unmarshal([]byte(args[0].String()), &r); err != nil {
			return response(nil, err)
		}
		if isPredict {
			x, e := engine.Predict(r.Model, r.Signals)
			return response(x, e)
		}
		x, e := engine.Evaluate(r.Labels, r.Scores, r.Threshold)
		return response(x, e)
	})
}
func main() {
	p := call(true)
	m := call(false)
	js.Global().Set("healthPredictGo", p)
	js.Global().Set("healthMetricsGo", m)
	select {}
}
