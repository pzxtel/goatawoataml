import XCTest
import GoataCore

final class LawTableTests: XCTestCase {
    func testLoadsLawTable() throws {
        let table = try LawTable.load(Fixtures.golden.appendingPathComponent("laws.json"))
        XCTAssertEqual(table.laws.count, 10)
        XCTAssertEqual(table.laws[0].name, "straight_feet")
        XCTAssertEqual(table.laws[0].goataAt, 7)
        XCTAssertEqual(table.laws[0].weight, 2)
        XCTAssertEqual(table.laws.filter(\.twoSided).map(\.name), ["back_chain"])
        XCTAssertEqual(
            table.laws.filter(\.flat).map(\.name),
            ["narrow_base", "knee_bow", "back_chain", "heel_away"])
        XCTAssertEqual(table.minFps, 15)
    }

    func testTrackFpsUsesMedian() {
        let t = [0, 0.1, 0.3, 0.35, 1.35]  // rates 10, 5, 20, 1
        let track = Track(
            t: t,
            world: Array(repeating: Array(repeating: .zero, count: 33), count: 5),
            image: Array(repeating: Array(repeating: .zero, count: 33), count: 5),
            visibility: Array(repeating: Array(repeating: 1, count: 33), count: 5),
            aspect: 1, roll: Array(repeating: 0, count: 5))
        XCTAssertEqual(track.fps, 7.5, accuracy: 1e-9)
        XCTAssertEqual(track.duration, 1.35)
        XCTAssertEqual(track.slice(1..<3).t, [0.1, 0.3])
        XCTAssertEqual(track.slice(3..<9).count, 2)  // clipped like Python
        XCTAssertTrue(track.slice(0..<1).fps.isNaN)
        XCTAssertEqual(track.slice(0..<0).duration, 0)
    }
}
