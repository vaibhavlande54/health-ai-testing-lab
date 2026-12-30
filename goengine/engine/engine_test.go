package engine

import (
	"math"
	"testing"
)

func TestLogistic(t *testing.T) {
	m := Model{Type: "logistic", Coef: []float64{1, 1, 1, 1}, Intercept: -2}
	v, e := Predict(m, []float64{50, 50, 50, 50})
	if e != nil || math.Abs(v-.5) > 1e-9 {
		t.Fatal(v, e)
	}
	if _, e = Predict(m, []float64{-1, 50, 50, 50}); e == nil {
		t.Fatal("accepted bad input")
	}
	if _, e = Predict(m, []float64{1}); e == nil {
		t.Fatal("accepted short input")
	}
}
func TestForest(t *testing.T) {
	m := Model{Type: "forest", Trees: []Tree{{F: []int{0, -2, -2}, T: []float64{.5, -2, -2}, L: []int{1, -1, -1}, R: []int{2, -1, -1}, P: []float64{.5, .1, .9}}}}
	p, e := Predict(m, []float64{20, 20, 20, 20})
	if e != nil || p != .1 {
		t.Fatal(p, e)
	}
	p, e = Predict(m, []float64{90, 20, 20, 20})
	if e != nil || p != .9 {
		t.Fatal(p, e)
	}
}
func TestMetrics(t *testing.T) {
	m, e := Evaluate([]int{0, 1, 0, 1}, []float64{.1, .8, .7, .4}, .5)
	if e != nil || m.TP != 1 || m.TN != 1 || m.FN != 1 || m.FP != 1 || m.Accuracy != .5 || m.AUC != .75 {
		t.Fatal(m, e)
	}
	m, e = Evaluate([]int{0, 1}, []float64{.5, .5}, .5)
	if e != nil || m.AUC != .5 {
		t.Fatal(m, e)
	}
	m, e = Evaluate([]int{1}, []float64{.2}, .5)
	if e != nil || m.AUCDefined {
		t.Fatal(m, e)
	}
}
