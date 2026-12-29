#import "ane/Handoff.hpp"

#include <dispatch/dispatch.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace splash::ane {
namespace {

enum class Phase : uint8_t { Queued, Started, Succeeded, Failed };
// `started`: when the event was seen to reach `ready`; `ran`: from then, or the last job's report if later, to its own.
struct Job final {
  Phase phase = Phase::Queued;
  AwakeClock::duration expected{};
  AwakeClock::time_point started{};
  AwakeClock::duration ran{};
};
// How long before a job's expected end the GPU is woken: what waking takes, and what a job may end early by.
constexpr auto kWakeLead = std::chrono::microseconds(600);
// A job that has not started.
struct Waiting final {
  uint64_t id = 0, ready = 0, done = 0;
  Handoff::Start start;
  uint32_t lane = 0, program = 0;
};

} // namespace

struct Handoff::State final {
  State(std::vector<metal::SharedEvent> events, AwakeClock::duration bound, std::function<void()> wake)
      : events(std::move(events)), bound(bound), values(this->events.size()) {
    waker = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, DISPATCH_TIMER_STRICT,
                                   dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0));
    dispatch_source_set_event_handler(waker, ^{
      wake();
    });
    dispatch_source_set_timer(waker, DISPATCH_TIME_FOREVER, DISPATCH_TIME_FOREVER, 0);
    dispatch_activate(waker);
  }
  ~State() { dispatch_source_cancel(waker); }

  // Brings the events to the highest values allocated. Under `mutex`.
  void raise() {
    for (size_t lane = 0; lane < events.size(); ++lane) events[lane].signal(values[lane]);
  }
  // Keeps the first reason and raises the events. Under `mutex`.
  void retire(std::string why) {
    if (!retired) {
      retired = true;
      reason = std::move(why);
    }
    raise();
    for (const Waiting &job : waiting) {
      outstanding.erase(job.id);
      if (const auto found = jobs.find(job.id); found != jobs.end()) found->second.phase = Phase::Failed;
    }
    waiting.clear();
    changed.notify_all();
  }
  // Under `mutex`.
  void fail(Phase &phase, std::string why) {
    phase = Phase::Failed;
    retire(std::move(why));
  }

  // dispatch_time counts mach absolute time, which stops while the Mac sleeps, as AwakeClock does.
  static dispatch_time_t after(AwakeClock::duration time) noexcept {
    return dispatch_time(DISPATCH_TIME_NOW, std::chrono::duration_cast<std::chrono::nanoseconds>(time).count());
  }
  static void reached(std::shared_ptr<State> state, uint64_t id) noexcept {
    AwakeClock::duration expected{};
    {
      std::lock_guard lock(state->mutex);
      const auto job = state->jobs.find(id);
      if (job == state->jobs.end() || job->second.phase != Phase::Queued) return;
      job->second.phase = Phase::Started;
      job->second.started = AwakeClock::now();
      expected = job->second.expected;
    }
    if (expected > kWakeLead)
      dispatch_source_set_timer(state->waker, after(expected - kWakeLead), DISPATCH_TIME_FOREVER, 0);
    dispatch_after(after(state->bound), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^{
                     expired(state, id);
                   });
  }
  static void expired(const std::shared_ptr<State> &state, uint64_t id) noexcept {
    try {
      std::lock_guard lock(state->mutex);
      const auto job = state->jobs.find(id);
      if (job != state->jobs.end() && job->second.phase == Phase::Started)
        state->fail(job->second.phase, "an evaluation did not complete within " + secondsText(state->bound) + " s");
    } catch (...) {
    }
  }
  // Only a job's first report counts.
  static void reported(const std::shared_ptr<State> &state, uint64_t id, uint32_t program, bool success) noexcept {
    try {
      std::unique_lock lock(state->mutex);
      if (!state->outstanding.erase(id)) return;
      --state->started[program];
      state->changed.notify_all();
      state->settle(id, success);
      // An evaluation that ran past the retirement brought its event back to its own value.
      if (state->retired) state->raise();
      advance(state, lock);
    } catch (...) {
    }
  }
  // Under `mutex`.
  void settle(uint64_t id, bool success) {
    const auto found = jobs.find(id);
    if (found == jobs.end()) return;
    Job &job = found->second;
    if (job.phase == Phase::Failed) return;
    if (!success) {
      fail(job.phase, "an evaluation failed");
      return;
    }
    const AwakeClock::time_point now = AwakeClock::now();
    if (job.phase == Phase::Started) job.ran = now - std::max(job.started, lastReport);
    lastReport = now;
    job.phase = Phase::Succeeded;
  }
  // Starts the jobs that may, one thread at a time so that they keep their order. `lock` holds `mutex`.
  static void advance(const std::shared_ptr<State> &state, std::unique_lock<std::mutex> &lock) {
    if (state->advancing) return;
    state->advancing = true;
    while (!state->waiting.empty() && state->started[state->waiting.front().program] < kMostStarted) {
      const Waiting job = std::move(state->waiting.front());
      state->waiting.pop_front();
      ++state->started[job.program];
      lock.unlock();
      const metal::SharedEvent &event = state->events[job.lane];
      std::string failure;
      try {
        job.start(event, job.ready, job.done, [state, id = job.id, program = job.program](bool success) {
          reported(state, id, program, success);
        });
        event.notify(job.ready, [state, id = job.id] { reached(state, id); });
      } catch (const std::exception &error) {
        failure = std::string("an evaluation could not start: ") + error.what();
      } catch (...) {
        failure = "an evaluation could not start";
      }
      lock.lock();
      if (failure.empty()) continue;
      if (state->outstanding.erase(job.id)) --state->started[job.program];
      if (const auto found = state->jobs.find(job.id); found != state->jobs.end())
        state->fail(found->second.phase, std::move(failure));
    }
    state->advancing = false;
  }

  std::mutex mutex;
  std::condition_variable changed;
  const std::vector<metal::SharedEvent> events;
  const AwakeClock::duration bound;
  dispatch_source_t waker;
  // The highest value of each event allocated.
  std::vector<uint64_t> values;
  AwakeClock::time_point lastReport{};
  // The jobs of the command queued last, until finish() or cancel().
  std::unordered_map<uint64_t, Job> jobs;
  // Queued and not reported, of any command.
  std::unordered_set<uint64_t> outstanding;
  std::deque<Waiting> waiting;
  // How many jobs of each program started and have not reported.
  std::unordered_map<uint32_t, uint32_t> started;
  // Whether a thread is starting jobs.
  bool advancing = false;
  uint64_t lastJob = 0;
  bool retired = false;
  std::string reason;
};

Handoff::Handoff(metal::MetalBackend &backend, AwakeClock::duration bound, uint32_t lanes) {
  std::vector<metal::SharedEvent> events;
  while (events.size() < lanes) events.push_back(backend.newSharedEvent());
  state_ = std::make_shared<State>(std::move(events), bound, backend.newWaker());
}

Handoff::~Handoff() {
  try {
    cancel("the handoff ended");
  } catch (...) {
  }
}

const metal::SharedEvent &Handoff::event(uint32_t lane) const { return state_->events.at(lane); }

uint64_t Handoff::next(uint32_t lane) {
  std::lock_guard lock(state_->mutex);
  const uint64_t value = ++state_->values.at(lane);
  if (state_->retired) state_->events[lane].signal(value);
  return value;
}

void Handoff::queue(uint64_t ready, uint64_t done, Start start, uint32_t lane, uint32_t program,
                    AwakeClock::duration expected) {
  if (lane >= state_->events.size()) throw std::out_of_range("no such lane of a handoff");
  std::unique_lock lock(state_->mutex);
  const uint64_t id = ++state_->lastJob;
  if (state_->retired) {
    state_->jobs.emplace(id, Job{.phase = Phase::Failed});
    return;
  }
  state_->jobs.emplace(id, Job{.expected = expected});
  state_->outstanding.insert(id);
  state_->waiting.push_back({id, ready, done, std::move(start), lane, program});
  State::advance(state_, lock);
}

std::optional<Handoff::Ran> Handoff::finish() {
  State &state = *state_;
  std::unique_lock lock(state.mutex);
  const auto settled = [&] {
    bool succeeded = true;
    for (const auto &[id, job] : state.jobs) {
      if (job.phase == Phase::Failed) return true;
      succeeded &= job.phase == Phase::Succeeded;
    }
    return succeeded;
  };
  if (!state.changed.wait_until(lock, AwakeClock::now() + state.bound, settled))
    for (auto &[id, job] : state.jobs)
      if (job.phase != Phase::Succeeded)
        state.fail(job.phase, "an evaluation did not report within " + secondsText(state.bound) + " s of its command");
  std::optional<Ran> ran = Ran{};
  for (const auto &[id, job] : state.jobs) {
    if (job.phase != Phase::Succeeded) {
      ran.reset();
      break;
    }
    ran->total += job.ran;
    ran->longest = std::max(ran->longest, job.ran);
  }
  state.jobs.clear();
  return ran;
}

void Handoff::cancel(std::string reason) {
  State &state = *state_;
  std::unique_lock lock(state.mutex);
  state.retire(std::move(reason));
  state.jobs.clear();
  state.changed.wait_until(lock, AwakeClock::now() + state.bound, [&] { return state.outstanding.empty(); });
}

void Handoff::retire(std::string reason) {
  std::lock_guard lock(state_->mutex);
  state_->retire(std::move(reason));
}

bool Handoff::retired() const {
  std::lock_guard lock(state_->mutex);
  return state_->retired;
}

bool Handoff::idle() const {
  std::lock_guard lock(state_->mutex);
  return state_->outstanding.empty();
}

std::string Handoff::reason() const {
  std::lock_guard lock(state_->mutex);
  return state_->reason;
}

} // namespace splash::ane
