/// Local maxima of `x`, as scipy.signal.find_peaks finds them. A plateau counts as its middle sample.
/// Between equally high peaks closer than `distance`, the later one stays.
func findPeaks(_ x: [Double], prominence: Double? = nil, distance: Double? = nil) -> [Int] {
    var peaks: [Int] = []
    var i = 1
    while i < x.count - 1 {
        if x[i - 1] < x[i] {
            var ahead = i + 1
            while ahead < x.count - 1, x[ahead] == x[i] { ahead += 1 }
            if x[ahead] < x[i] {
                peaks.append((i + ahead - 1) / 2)
                i = ahead
            }
        }
        i += 1
    }

    if let distance {
        let apart = distance.rounded(.up)  // stays a Double: it can be infinite
        var keep = peaks.map { _ in true }
        for j in peaks.indices.sorted(by: { (x[peaks[$0]], $0) > (x[peaks[$1]], $1) }) where keep[j] {
            var k = j - 1
            while k >= 0, Double(peaks[j] - peaks[k]) < apart {
                keep[k] = false
                k -= 1
            }
            k = j + 1
            while k < peaks.count, Double(peaks[k] - peaks[j]) < apart {
                keep[k] = false
                k += 1
            }
        }
        peaks = peaks.indices.filter { keep[$0] }.map { peaks[$0] }
    }

    if let prominence {
        // shortcut: equal or slowly rising peaks that never drop by the limit cross the track
        // each, keep a stack of bases if long still stretches get slow
        peaks = peaks.filter { peak in
            /// Whether `x` drops by `prominence` before a strictly higher sample or the edge.
            func drops(_ side: some Sequence<Int>) -> Bool {
                for i in side {
                    guard x[i] <= x[peak] else { return false }
                    // Going on to the true base would cross the whole track when peaks are equal.
                    if x[peak] - x[i] >= prominence { return true }
                }
                return false
            }
            return drops((0..<peak).reversed()) && drops(peak + 1..<x.count)
        }
    }
    return peaks
}
