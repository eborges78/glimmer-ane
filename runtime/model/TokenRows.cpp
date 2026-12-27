#include "model/TokenRows.hpp"

#include "model/SsdReaders.hpp"

#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace splash::model {

TokenRows::TokenRows(SparseRowTable table, std::unique_ptr<RowReader> reader, std::shared_ptr<SsdReaders> readers)
    : table_(std::move(table)), reader_(std::move(reader)), readers_(std::move(readers)) {
  table_.validate();
  if (!reader_ || table_.offset + table_.rows * table_.rowBytes > reader_->size())
    throw std::invalid_argument("a token table past its file");
}

void TokenRows::gather(std::span<const uint32_t> ids, std::span<uint8_t> output, bool widened) const {
  if (!readers_) throw std::logic_error("a planned token table reads no rows");
  const uint64_t rowBytes = table_.rowBytes, outputBytes = rowBytes * (widened ? 2 : 1);
  if (output.size() < ids.size() * outputBytes) throw std::invalid_argument("token rows past their output");

  // The first row of each distinct id is read, the others copy it: a draft's block repeats its mask token.
  std::unordered_map<uint32_t, uint32_t> first;
  std::vector<uint32_t> distinct;
  std::vector<std::pair<uint32_t, uint32_t>> repeated;
  for (uint32_t row = 0; row < ids.size(); ++row) {
    const uint32_t id = ids[row] < table_.rows ? ids[row] : 0;
    const auto [at, added] = first.try_emplace(id, row);
    if (added) distinct.push_back(row);
    else repeated.emplace_back(row, at->second);
  }
  const auto rowAt = [&](uint32_t row) { return output.subspan(row * outputBytes, outputBytes); };
  readers_->run(distinct.size(), [&](size_t index) {
    const uint32_t row = distinct[index], id = ids[row] < table_.rows ? ids[row] : 0;
    const std::span<uint8_t> destination = rowAt(row);
    // A widened row is read into its second half, which the ascending loop below never overtakes.
    const std::span<uint8_t> stored = destination.last(rowBytes);
    reader_->read(table_.offset + id * rowBytes, stored);
    if (!widened) return;
    for (uint64_t at = 0; at < rowBytes; at += sizeof(uint16_t)) {
      uint16_t value;
      std::memcpy(&value, stored.data() + at, sizeof(value));
      const uint32_t wide = uint32_t{value} << 16;
      std::memcpy(destination.data() + 2 * at, &wide, sizeof(wide));
    }
  });
  reader_->checkUnchanged();
  for (const auto &[row, source] : repeated) std::memcpy(rowAt(row).data(), rowAt(source).data(), outputBytes);
}

} // namespace splash::model
