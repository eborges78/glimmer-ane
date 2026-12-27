#pragma once

#include "model/SparseRowStore.hpp"

#include <cstdint>
#include <memory>
#include <span>

namespace splash::model {

class SsdReaders;

// A BF16 token table that stays in its file. Its rows are read through the file cache, whose pages macOS takes back,
// so the table takes no memory of the budget. Host steps gather the rows of a command (QwenTarget::addEmbedding).
class TokenRows final {
public:
  // Without readers it only stands for the table while a load is planned.
  TokenRows(SparseRowTable table, std::unique_ptr<RowReader> reader, std::shared_ptr<SsdReaders> readers);

  // Writes ids[i]'s row at row i of `output`, as stored or widened to F32. An id past the table takes row 0, as the
  // GPU's gather does. Throws what the reader throws for a failed read or a file written since it was opened.
  void gather(std::span<const uint32_t> ids, std::span<uint8_t> output, bool widened) const;

  [[nodiscard]] const SparseRowTable &table() const noexcept { return table_; }

private:
  SparseRowTable table_;
  std::unique_ptr<RowReader> reader_;
  std::shared_ptr<SsdReaders> readers_;
};

} // namespace splash::model
