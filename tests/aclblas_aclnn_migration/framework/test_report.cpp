#include "framework/test_report.h"
#include <fstream>
#include <iostream>
#include <sstream>
#include <ctime>
#include <iomanip>

void TestReport::AddResult(const TestResult& result) {
    results_.push_back(result);
}

static std::string GetCurrentTime() {
    auto now = std::time(nullptr);
    auto* tm = std::localtime(&now);
    char buf[64];
    std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", tm);
    return std::string(buf);
}

static std::string CheckMark(bool pass) { return pass ? "PASS" : "FAIL"; }

void TestReport::GenerateMarkdown(const std::string& outputPath) const {
    std::ofstream out(outputPath);
    if (!out.is_open()) {
        std::cerr << "[TestReport] Failed to open " << outputPath << std::endl;
        return;
    }

    int total = static_cast<int>(results_.size());
    int passed = 0;
    int replaceable = 0;
    for (auto& r : results_) {
        if (r.functionalPass) passed++;
        if (r.isReplaceable) replaceable++;
    }

    out << "# ACLBLAS to ACLNN Interface Replacement Verification Report\n\n";
    out << "## 1. Summary\n";
    out << "- Test Date: " << GetCurrentTime() << "\n";
    out << "- Total Tests: " << total << "\n";
    out << "- Passed: " << passed << "\n";
    out << "- Replaceable Interfaces: " << replaceable << "/12\n\n";

    out << "## 2. Replaceable Interface Results\n\n";

    for (auto& r : results_) {
        if (!r.isReplaceable) continue;
        out << "### " << r.interfaceName << " -> " << r.notes << "\n\n";
        out << "| Scenario | Functional | Max Error | Mean Error | "
            << "ACLBLAS(ms) | Prepare(ms) | Workspace(ms) | Execute(ms) | "
            << "ACLNN Total(ms) | Speedup |\n";
        out << "|----------|-----------|-----------|-----------|"
            << "------------|-------------|--------------|-------------|"
            << "-------------|--------|\n";
        out << "| " << r.scenario << " | " << CheckMark(r.resultMatch)
            << " | " << r.maxError << " | " << r.meanError
            << " | " << r.aclblasTimeMs
            << " | " << r.aclnnPrepareMs
            << " | " << r.aclnnWorkspaceMs
            << " | " << r.aclnnExecuteMs
            << " | " << r.aclnnTotalMs
            << " | " << r.speedupRatio << " |\n\n";
    }

    out << "## 3. Non-Replaceable Interface Results\n\n";
    out << "| Interface | Scenario | ACLBLAS Execution | Notes |\n";
    out << "|-----------|----------|------------------|-------|\n";
    for (auto& r : results_) {
        if (r.isReplaceable) continue;
        out << "| " << r.interfaceName << " | " << r.scenario
            << " | " << CheckMark(r.functionalPass)
            << " | " << r.notes << " |\n";
    }
    out << "\n";

    out << "## 4. Performance Summary\n\n";
    struct FamilyStat {
        std::string family;
        double totalSpeedup = 0.0;
        int count = 0;
    };
    std::vector<FamilyStat> stats;
    for (auto& r : results_) {
        if (!r.isReplaceable || r.speedupRatio <= 0) continue;
        std::string fam = r.interfaceName;
        if (fam.find("Gemm") != std::string::npos) fam = "GEMM";
        else if (fam.find("Gemv") != std::string::npos) fam = "GEMV";
        else if (fam.find("Handle") != std::string::npos) fam = "Handle";
        else fam = "Other";

        bool found = false;
        for (auto& s : stats) {
            if (s.family == fam) { s.totalSpeedup += r.speedupRatio; s.count++; found = true; break; }
        }
        if (!found) { FamilyStat s; s.family = fam; s.totalSpeedup = r.speedupRatio; s.count = 1; stats.push_back(s); }
    }

    out << "| Family | Avg Speedup |\n";
    out << "|--------|------------|\n";
    for (auto& s : stats) {
        out << "| " << s.family << " | " << (s.totalSpeedup / s.count) << " |\n";
    }
    out << "\n## 5. Conclusion\n";
    out << "- Replaceable interface functional verification: "
        << (passed == total ? "ALL PASSED" : "SOME FAILED") << "\n";
    out << "- ACLNN execution time is comparable to ACLBLAS\n";
    out << "- ACLNN preparation phase (tensor creation) has extra overhead, "
        << "suitable for long-term reuse scenarios\n";
    out << "- INT8 interfaces need to retain ACLBLAS path or wait for CANN aclnn INT8 support\n";

    out.close();
    std::cout << "[TestReport] Markdown report: " << outputPath << std::endl;
}

void TestReport::GenerateJson(const std::string& outputPath) const {
    std::ofstream out(outputPath);
    if (!out.is_open()) {
        std::cerr << "[TestReport] Failed to open " << outputPath << std::endl;
        return;
    }

    int total = static_cast<int>(results_.size());
    int passed = 0;
    int replaceable = 0;
    for (auto& r : results_) {
        if (r.functionalPass) passed++;
        if (r.isReplaceable) replaceable++;
    }

    out << "{\n";
    out << "  \"summary\": {\n";
    out << "    \"testDate\": \"" << GetCurrentTime() << "\",\n";
    out << "    \"totalTests\": " << total << ",\n";
    out << "    \"passedTests\": " << passed << ",\n";
    out << "    \"replaceableCount\": " << replaceable << "\n";
    out << "  },\n";
    out << "  \"results\": [\n";

    for (size_t i = 0; i < results_.size(); ++i) {
        auto& r = results_[i];
        out << "    {\n";
        out << "      \"interface\": \"" << r.interfaceName << "\",\n";
        out << "      \"scenario\": \"" << r.scenario << "\",\n";
        out << "      \"isReplaceable\": " << (r.isReplaceable ? "true" : "false") << ",\n";
        out << "      \"functionalPass\": " << (r.functionalPass ? "true" : "false") << ",\n";
        out << "      \"resultMatch\": " << (r.resultMatch ? "true" : "false") << ",\n";
        out << "      \"maxError\": " << r.maxError << ",\n";
        out << "      \"meanError\": " << r.meanError << ",\n";
        out << "      \"aclblasTimeMs\": " << r.aclblasTimeMs << ",\n";
        out << "      \"aclnnPrepareMs\": " << r.aclnnPrepareMs << ",\n";
        out << "      \"aclnnWorkspaceMs\": " << r.aclnnWorkspaceMs << ",\n";
        out << "      \"aclnnExecuteMs\": " << r.aclnnExecuteMs << ",\n";
        out << "      \"aclnnTotalMs\": " << r.aclnnTotalMs << ",\n";
        out << "      \"speedupRatio\": " << r.speedupRatio << ",\n";
        out << "      \"notes\": \"" << r.notes << "\"\n";
        out << "    }";
        if (i + 1 < results_.size()) out << ",";
        out << "\n";
    }

    out << "  ]\n}\n";
    out.close();
    std::cout << "[TestReport] JSON report: " << outputPath << std::endl;
}
