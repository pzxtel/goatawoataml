import GoataCore
import SwiftUI

@main
struct GoataApp: App {
    private let table = Result {
        try LawTable.load(Bundle.main.bundleURL.appendingPathComponent("laws.json"))
    }

    var body: some Scene {
        WindowGroup {
            switch table {
            case .success(let table): ContentView(table: table)
            case .failure(let error): RulesErrorView(error: error)
            }
        }
    }
}
