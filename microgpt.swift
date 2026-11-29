#!/usr/bin/env swift
/**
 Swift port of @karpathy's microgpt.py
 Compile with swiftc -O microgpt.swift -o microgpt
 Then execute ./microgpt
 */

import Foundation

// MARK: - Deterministic RNG

struct SplitMix64: RandomNumberGenerator {
    private var state: UInt64

    init(seed: UInt64) {
        self.state = seed
    }

    mutating func next() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }

    mutating func nextUnitDouble() -> Double {
        // 53 random bits -> [0, 1)
        let upper53 = next() >> 11
        return Double(upper53) / 9007199254740992.0
    }

    mutating func nextGaussian(mean: Double = 0, std: Double = 1) -> Double {
        // Guard against log(0)
        let u1 = max(nextUnitDouble(), Double.leastNonzeroMagnitude)
        let u2 = nextUnitDouble()
        let z0 = sqrt(-2.0 * Foundation.log(u1)) * cos(2.0 * Double.pi * u2)
        return mean + std * z0
    }
}

let seed: UInt64 = 42
var rng = SplitMix64(seed: seed)

// MARK: - Dataset Loading

func loadDataset() -> [String] {
    let inputPath = "input.txt"
    let fileManager = FileManager.default
    
    if !fileManager.fileExists(atPath: inputPath) {
        print("Downloading dataset...")
        let namesURL = URL(string: "https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt")!
        do {
            let contents = try String(contentsOf: namesURL, encoding: .utf8)
            try contents.write(toFile: inputPath, atomically: true, encoding: .utf8)
        } catch {
            fatalError("Failed to download dataset: \(error)")
        }
    }
    
    do {
        let contents = try String(contentsOfFile: inputPath, encoding: .utf8)
        var docs = contents.components(separatedBy: .newlines)
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
        docs.shuffle(using: &rng)
        return docs
    } catch {
        fatalError("Failed to read dataset: \(error)")
    }
}

let docs = loadDataset()
print("num docs: \(docs.count)")

// MARK: - Tokenizer

let uchars = Array(Set(docs.joined())).sorted()
let BOS = uchars.count
let vocabSize = uchars.count + 1
let stoi: [Character: Int] = Dictionary(uniqueKeysWithValues: uchars.enumerated().map { ($1, $0) })
print("vocab size: \(vocabSize)")

// MARK: - Autograd (Value class for automatic differentiation)

class Value {
    var data: Double
    var grad: Double = 0
    var children: [Value]
    var localGrads: [Double]
    
    init(_ data: Double, children: [Value] = [], localGrads: [Double] = []) {
        self.data = data
        self.children = children
        self.localGrads = localGrads
    }
    
    static func + (lhs: Value, rhs: Value) -> Value {
        return Value(lhs.data + rhs.data, children: [lhs, rhs], localGrads: [1, 1])
    }
    
    static func + (lhs: Value, rhs: Double) -> Value {
        return lhs + Value(rhs)
    }
    
    static func + (lhs: Double, rhs: Value) -> Value {
        return Value(lhs) + rhs
    }
    
    static func * (lhs: Value, rhs: Value) -> Value {
        return Value(lhs.data * rhs.data, children: [lhs, rhs], localGrads: [rhs.data, lhs.data])
    }
    
    static func * (lhs: Value, rhs: Double) -> Value {
        return lhs * Value(rhs)
    }
    
    static func * (lhs: Double, rhs: Value) -> Value {
        return Value(lhs) * rhs
    }
    
    static func - (lhs: Value, rhs: Value) -> Value {
        return lhs + (rhs * -1)
    }
    
    static func - (lhs: Value, rhs: Double) -> Value {
        return lhs + (-rhs)
    }
    
    static func / (lhs: Value, rhs: Value) -> Value {
        return lhs * rhs.pow(-1)
    }
    
    static func / (lhs: Value, rhs: Double) -> Value {
        return lhs * Value(rhs).pow(-1)
    }
    
    static prefix func - (value: Value) -> Value {
        return value * -1
    }
    
    func pow(_ exponent: Double) -> Value {
        return Value(Foundation.pow(data, exponent), 
                    children: [self], 
                    localGrads: [exponent * Foundation.pow(data, exponent - 1)])
    }
    
    func log() -> Value {
        return Value(Foundation.log(data), children: [self], localGrads: [1.0 / data])
    }
    
    func exp() -> Value {
        let expVal = Foundation.exp(data)
        return Value(expVal, children: [self], localGrads: [expVal])
    }
    
    func relu() -> Value {
        return Value(max(0, data), children: [self], localGrads: [data > 0 ? 1 : 0])
    }
    
    func backward() {
        var topo: [Value] = []
        var visited = Set<ObjectIdentifier>()
        
        func buildTopo(_ v: Value) {
            let id = ObjectIdentifier(v)
            if !visited.contains(id) {
                visited.insert(id)
                for child in v.children {
                    buildTopo(child)
                }
                topo.append(v)
            }
        }
        
        buildTopo(self)
        grad = 1
        
        for v in topo.reversed() {
            for (child, localGrad) in zip(v.children, v.localGrads) {
                child.grad += localGrad * v.grad
            }
        }
    }
}

// MARK: - Random Utilities

func gauss(mean: Double = 0, std: Double = 1) -> Double {
    return rng.nextGaussian(mean: mean, std: std)
}

// MARK: - Model Parameters

let nLayer = 1
let nEmbd = 16
let blockSize = 16
let nHead = 4
let headDim = nEmbd / nHead

func matrix(nout: Int, nin: Int, std: Double = 0.08) -> [[Value]] {
    return (0..<nout).map { _ in
        (0..<nin).map { _ in Value(gauss(std: std)) }
    }
}

var stateDict: [String: [[Value]]] = [
    "wte": matrix(nout: vocabSize, nin: nEmbd),
    "wpe": matrix(nout: blockSize, nin: nEmbd),
    "lm_head": matrix(nout: vocabSize, nin: nEmbd)
]

for i in 0..<nLayer {
    stateDict["layer\(i).attn_wq"] = matrix(nout: nEmbd, nin: nEmbd)
    stateDict["layer\(i).attn_wk"] = matrix(nout: nEmbd, nin: nEmbd)
    stateDict["layer\(i).attn_wv"] = matrix(nout: nEmbd, nin: nEmbd)
    stateDict["layer\(i).attn_wo"] = matrix(nout: nEmbd, nin: nEmbd)
    stateDict["layer\(i).mlp_fc1"] = matrix(nout: 4 * nEmbd, nin: nEmbd)
    stateDict["layer\(i).mlp_fc2"] = matrix(nout: nEmbd, nin: 4 * nEmbd)
}

let paramKeys = stateDict.keys.sorted()
let params = paramKeys.flatMap { key in
    stateDict[key]!.flatMap { $0 }
}
print("num params: \(params.count)")

// MARK: - Model Architecture

func linear(_ x: [Value], _ w: [[Value]]) -> [Value] {
    return w.map { wo in
        zip(wo, x).map(*).reduce(Value(0), +)
    }
}

func softmax(_ logits: [Value]) -> [Value] {
    let maxVal = logits.map { $0.data }.max()!
    let exps = logits.map { ($0 - maxVal).exp() }
    let total = exps.reduce(Value(0), +)
    return exps.map { $0 / total }
}

func rmsnorm(_ x: [Value]) -> [Value] {
    let ms = x.map { $0 * $0 }.reduce(Value(0), +) / Double(x.count)
    let scale = (ms + 1e-5).pow(-0.5)
    return x.map { $0 * scale }
}

func gpt(tokenId: Int, posId: Int, keys: inout [[[Value]]], values: inout [[[Value]]]) -> [Value] {
    let tokEmb = stateDict["wte"]![tokenId]
    let posEmb = stateDict["wpe"]![posId]
    var x = zip(tokEmb, posEmb).map(+)
    x = rmsnorm(x)
    
    for li in 0..<nLayer {
        // Multi-head Attention
        let xResidual = x
        x = rmsnorm(x)
        let q = linear(x, stateDict["layer\(li).attn_wq"]!)
        let k = linear(x, stateDict["layer\(li).attn_wk"]!)
        let v = linear(x, stateDict["layer\(li).attn_wv"]!)
        keys[li].append(k)
        values[li].append(v)
        
        var xAttn: [Value] = []
        for h in 0..<nHead {
            let hs = h * headDim
            let qH = Array(q[hs..<hs+headDim])
            let kH = keys[li].map { Array($0[hs..<hs+headDim]) }
            let vH = values[li].map { Array($0[hs..<hs+headDim]) }
            
            let attnLogits: [Value] = kH.map { kt in
                let dotProduct = zip(qH, kt).map { q, k in q * k }.reduce(Value(0), +)
                let scale = sqrt(Double(headDim))
                return dotProduct / scale
            }
            let attnWeights = softmax(attnLogits)
            
            let headOut: [Value] = (0..<headDim).map { j in
                let values = (0..<vH.count).map { t in 
                    attnWeights[t] * vH[t][j]
                }
                return values.reduce(Value(0), +)
            }
            xAttn.append(contentsOf: headOut)
        }
        
        x = linear(xAttn, stateDict["layer\(li).attn_wo"]!)
        x = zip(x, xResidual).map(+)
        
        // MLP block
        let xResidual2 = x
        x = rmsnorm(x)
        x = linear(x, stateDict["layer\(li).mlp_fc1"]!)
        x = x.map { $0.relu() }
        x = linear(x, stateDict["layer\(li).mlp_fc2"]!)
        x = zip(x, xResidual2).map(+)
    }
    
    let logits = linear(x, stateDict["lm_head"]!)
    return logits
}

// MARK: - Adam Optimizer

let learningRate = 0.01
let beta1 = 0.85
let beta2 = 0.99
let epsAdam = 1e-8

var m = Array(repeating: 0.0, count: params.count)
var v = Array(repeating: 0.0, count: params.count)

// MARK: - Training Loop

let numSteps = 1000

for step in 0..<numSteps {
    let doc = docs[step % docs.count]
    let tokens = [BOS] + doc.map { ch in stoi[ch]! } + [BOS]
    let n = min(blockSize, tokens.count - 1)
    
    var keys = (0..<nLayer).map { _ in [[Value]]() }
    var values = (0..<nLayer).map { _ in [[Value]]() }
    var losses: [Value] = []
    
    for posId in 0..<n {
        let tokenId = tokens[posId]
        let targetId = tokens[posId + 1]
        let logits = gpt(tokenId: tokenId, posId: posId, keys: &keys, values: &values)
        let probs = softmax(logits)
        let lossT = -probs[targetId].log()
        losses.append(lossT)
    }
    
    let loss = losses.reduce(Value(0), +) / Double(n)
    
    loss.backward()
    
    let lrT = learningRate * (1 - Double(step) / Double(numSteps))
    for i in 0..<params.count {
        let p = params[i]
        m[i] = beta1 * m[i] + (1 - beta1) * p.grad
        v[i] = beta2 * v[i] + (1 - beta2) * p.grad * p.grad
        let mHat = m[i] / (1 - Foundation.pow(beta1, Double(step + 1)))
        let vHat = v[i] / (1 - Foundation.pow(beta2, Double(step + 1)))
        p.data -= lrT * mHat / (sqrt(vHat) + epsAdam)
        p.grad = 0
    }
    
    print(String(format: "step %4d / %4d | loss %.4f", step + 1, numSteps, loss.data), terminator: "\r")
    fflush(stdout)
}

// MARK: - Inference

print("\n--- inference (new, hallucinated names) ---")

let temperature = 0.5

for sampleIdx in 0..<20 {
    var keys = (0..<nLayer).map { _ in [[Value]]() }
    var values = (0..<nLayer).map { _ in [[Value]]() }
    var tokenId = BOS
    var sample: [Character] = []
    
    for posId in 0..<blockSize {
        let logits = gpt(tokenId: tokenId, posId: posId, keys: &keys, values: &values)
        let probs = softmax(logits.map { $0 / temperature })
        
        // Random choice weighted by probabilities
        let weights = probs.map { $0.data }
        let total = weights.reduce(0, +)
        var r = rng.nextUnitDouble() * total
        tokenId = 0
        for (idx, weight) in weights.enumerated() {
            r -= weight
            if r <= 0 {
                tokenId = idx
                break
            }
        }
        
        if tokenId == BOS {
            break
        }
        sample.append(uchars[tokenId])
    }
    
    print(String(format: "sample %2d: %@", sampleIdx + 1, String(sample)))
}
