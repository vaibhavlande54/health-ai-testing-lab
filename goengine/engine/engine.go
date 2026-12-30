// Health AI Testing Lab: simulated patterns only. No medical or clinical use.
package engine

import (
	"errors"
	"math"
	"sort"
)

type Tree struct {
	F []int     `json:"f"`
	T []float64 `json:"t"`
	L []int     `json:"l"`
	R []int     `json:"r"`
	P []float64 `json:"p"`
}
type Model struct {
	Type      string    `json:"type"`
	Coef      []float64 `json:"coef"`
	Intercept float64   `json:"intercept"`
	Trees     []Tree    `json:"trees"`
}

func valid(p float64) bool { return !math.IsNaN(p) && !math.IsInf(p, 0) }
func Predict(m Model, signals []float64) (float64, error) {
	if len(signals) != 4 {
		return 0, errors.New("four synthetic signals required")
	}
	for _, x := range signals {
		if !valid(x) || x < 0 || x > 100 {
			return 0, errors.New("signal must be 0–100")
		}
	}
	switch m.Type {
	case "logistic":
		if len(m.Coef) != 4 || !valid(m.Intercept) {
			return 0, errors.New("invalid model")
		}
		z := m.Intercept
		for i, x := range signals {
			if !valid(m.Coef[i]) {
				return 0, errors.New("invalid coefficient")
			}
			z += x / 100 * m.Coef[i]
		}
		if z >= 0 {
			return 1 / (1 + math.Exp(-z)), nil
		}
		e := math.Exp(z)
		return e / (1 + e), nil
	case "forest":
		if len(m.Trees) == 0 {
			return 0, errors.New("empty forest")
		}
		sum := 0.0
		for _, t := range m.Trees {
			n := len(t.F)
			if n == 0 || len(t.P) != n || len(t.L) != n || len(t.R) != n || len(t.T) != n {
				return 0, errors.New("bad tree")
			}
			node := 0
			found := false
			for step := 0; step <= n; step++ {
				if node < 0 || node >= n {
					return 0, errors.New("bad tree index")
				}
				if t.L[node] == -1 && t.R[node] == -1 {
					p := t.P[node]
					if !valid(p) || p < 0 || p > 1 {
						return 0, errors.New("invalid leaf")
					}
					sum += p
					found = true
					break
				}
				f := t.F[node]
				if f < 0 || f >= len(signals) || !valid(t.T[node]) {
					return 0, errors.New("invalid branch")
				}
				if float64(float32(signals[f]/100)) <= t.T[node] {
					node = t.L[node]
				} else {
					node = t.R[node]
				}
			}
			if !found {
				return 0, errors.New("tree cycle")
			}
		}
		return sum / float64(len(m.Trees)), nil
	default:
		return 0, errors.New("unknown model")
	}
}

type Bin struct {
	Count    int     `json:"count"`
	Mean     float64 `json:"mean"`
	Observed float64 `json:"observed"`
}
type Metrics struct {
	N           int     `json:"n"`
	TN          int     `json:"tn"`
	FP          int     `json:"fp"`
	FN          int     `json:"fn"`
	TP          int     `json:"tp"`
	Accuracy    float64 `json:"accuracy"`
	Precision   float64 `json:"precision"`
	Recall      float64 `json:"recall"`
	Specificity float64 `json:"specificity"`
	F1          float64 `json:"f1"`
	AUC         float64 `json:"auc"`
	AUCDefined  bool    `json:"aucDefined"`
	Brier       float64 `json:"brier"`
	Bins        []Bin   `json:"bins"`
}
type pair struct {
	p float64
	y int
}

func div(a, b float64) float64 {
	if b == 0 {
		return 0
	}
	return a / b
}
func Evaluate(labels []int, scores []float64, threshold float64) (Metrics, error) {
	var m Metrics
	if len(labels) != len(scores) || len(labels) == 0 || !valid(threshold) || threshold < 0 || threshold > 1 {
		return m, errors.New("invalid evaluation inputs")
	}
	m.N = len(labels)
	m.Bins = make([]Bin, 10)
	a := make([]pair, m.N)
	pos, neg := 0, 0
	for i, y := range labels {
		p := scores[i]
		if (y != 0 && y != 1) || !valid(p) || p < 0 || p > 1 {
			return m, errors.New("invalid label or score")
		}
		a[i] = pair{p, y}
		if y == 1 {
			pos++
		} else {
			neg++
		}
		if p >= threshold {
			if y == 1 {
				m.TP++
			} else {
				m.FP++
			}
		} else {
			if y == 1 {
				m.FN++
			} else {
				m.TN++
			}
		}
		m.Brier += (p - float64(y)) * (p - float64(y))
		b := int(p * 10)
		if b == 10 {
			b = 9
		}
		m.Bins[b].Count++
		m.Bins[b].Mean += p
		m.Bins[b].Observed += float64(y)
	}
	m.Accuracy = div(float64(m.TP+m.TN), float64(m.N))
	m.Precision = div(float64(m.TP), float64(m.TP+m.FP))
	m.Recall = div(float64(m.TP), float64(m.TP+m.FN))
	m.Specificity = div(float64(m.TN), float64(m.TN+m.FP))
	m.F1 = div(2*m.Precision*m.Recall, m.Precision+m.Recall)
	m.Brier /= float64(m.N)
	for i := range m.Bins {
		b := &m.Bins[i]
		if b.Count > 0 {
			b.Mean /= float64(b.Count)
			b.Observed /= float64(b.Count)
		}
	}
	if pos > 0 && neg > 0 {
		sort.Slice(a, func(i, j int) bool { return a[i].p < a[j].p })
		rankSum := 0.0
		for i := 0; i < len(a); {
			j := i + 1
			for j < len(a) && a[j].p == a[i].p {
				j++
			}
			rank := (float64(i+1) + float64(j)) / 2
			for k := i; k < j; k++ {
				if a[k].y == 1 {
					rankSum += rank
				}
			}
			i = j
		}
		m.AUC = div(rankSum-float64(pos*(pos+1))/2, float64(pos*neg))
		m.AUCDefined = true
	}
	return m, nil
}
