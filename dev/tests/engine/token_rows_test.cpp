#include "TestChecks.hpp"
#include "model/SsdReaders.hpp"
#include "model/TokenRows.hpp"

#include <atomic>
#include <cstring>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

using namespace splash::model;
using splash::test::rejects;
using splash::test::require;

namespace {

constexpr uint32_t kColumns = 48, kRows = 9, kRowBytes = kColumns * sizeof(uint16_t);
constexpr uint64_t kOffset = 77; // rows start past a header

uint16_t valueAt(uint32_t row, uint32_t column) { return static_cast<uint16_t>(row * 4099 + column * 257 + 1); }

class MemoryReader final : public RowReader {
public:
  MemoryReader() : bytes_(kOffset + kRows * kRowBytes) {
    for (uint32_t row = 0; row < kRows; ++row)
      for (uint32_t column = 0; column < kColumns; ++column) {
        const uint16_t value = valueAt(row, column);
        std::memcpy(bytes_.data() + kOffset + row * kRowBytes + column * sizeof(value), &value, sizeof(value));
      }
  }
  WeightReads read(uint64_t offset, std::span<uint8_t> out) override {
    reads.fetch_add(1);
    if (failing) throw SparseRowError("failed read");
    std::memcpy(out.data(), bytes_.data() + offset, out.size());
    return WeightReads::Cached;
  }
  void checkUnchanged() override {
    if (changed) throw SparseRowError("changed file");
  }
  [[nodiscard]] uint64_t size() const override { return bytes_.size(); }

  std::atomic<uint64_t> reads{0};
  std::atomic<bool> failing{false}, changed{false};

private:
  std::vector<uint8_t> bytes_;
};

struct Fixture final {
  MemoryReader *reader = nullptr;
  std::unique_ptr<TokenRows> rows;
  Fixture() {
    auto owned = std::make_unique<MemoryReader>();
    reader = owned.get();
    rows = std::make_unique<TokenRows>(SparseRowTable{"tokens", kRows, kRowBytes, kOffset}, std::move(owned),
                                       std::make_shared<SsdReaders>(kSsdReaders));
  }
};

// Repeated ids, and ids past the table, which take row 0.
const std::vector<uint32_t> kIds{3, 8, 3, 0, kRows, 5, 0xffffffffu, 8};
uint32_t rowOf(uint32_t id) { return id < kRows ? id : 0; }

void gathersStoredRows() {
  const Fixture fixture;
  std::vector<uint8_t> output(kIds.size() * kRowBytes);
  fixture.rows->gather(kIds, output, false);
  for (size_t row = 0; row < kIds.size(); ++row)
    for (uint32_t column = 0; column < kColumns; ++column) {
      uint16_t value;
      std::memcpy(&value, output.data() + row * kRowBytes + column * sizeof(value), sizeof(value));
      require(value == valueAt(rowOf(kIds[row]), column), "a gathered row differs from the table's");
    }
  require(fixture.reader->reads.load() == 4, "a gather reads each distinct row once");
}

void widensRows() {
  const Fixture fixture;
  std::vector<uint8_t> output(kIds.size() * kRowBytes * 2);
  fixture.rows->gather(kIds, output, true);
  for (size_t row = 0; row < kIds.size(); ++row)
    for (uint32_t column = 0; column < kColumns; ++column) {
      uint32_t value;
      std::memcpy(&value, output.data() + 2 * row * kRowBytes + column * sizeof(value), sizeof(value));
      require(value == uint32_t{valueAt(rowOf(kIds[row]), column)} << 16, "a widened row differs from the table's");
    }
}

void refusesBadReads() {
  const Fixture fixture;
  std::vector<uint8_t> output(kIds.size() * kRowBytes);
  rejects([&] { fixture.rows->gather(kIds, std::span(output).first(output.size() - 1), false); },
          "token rows past their output", "a gather past its output ran");
  fixture.reader->failing = true;
  rejects([&] { fixture.rows->gather(kIds, output, false); }, "failed read", "a failed read was hidden");
  fixture.reader->failing = false;
  fixture.reader->changed = true;
  rejects([&] { fixture.rows->gather(kIds, output, false); }, "changed file", "a changed file was hidden");
  rejects([] { TokenRows({"tokens", kRows + 1, kRowBytes, kOffset}, std::make_unique<MemoryReader>(), nullptr); },
          "a token table past its file", "a table past its file was taken");
}

} // namespace

int main() {
  try {
    gathersStoredRows();
    widensRows();
    refusesBadReads();
  } catch (const std::exception &error) {
    std::cerr << "token rows test failed: " << error.what() << '\n';
    return 1;
  }
  std::cout << "token rows tests passed\n";
  return 0;
}
