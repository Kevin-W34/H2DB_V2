#include "test_ycsb.h"
#include <unordered_set>
#include <numeric>
#include <random>
#include <stdexcept>
#include <cstring>
#include <queue>

namespace {
constexpr unsigned width = YCSB_REQ_PER_TXN;
using Batch = std::vector<YCSB_query>;
using Slots = std::vector<YCSBSlot>;
void require(bool ok, const std::string &message) {
    if (!ok) throw std::runtime_error(message);
}

// Exercise both real input generators on worker zero. Their scheduling IDs
// are intentionally different, but the requests and values must match.
struct CPUInput : YCSBCpuWorker<SILOHeader> {
    using YCSBCpuWorker::YCSBCpuWorker;
    ~CPUInput() { delete cc_manager_; }
    YCSB_query next() { GenerateQuery(); return query_; }
};
struct GPUInput : YCSBGpuWorker<SUBStreamHeader> {
    using YCSBGpuWorker::YCSBGpuWorker;
    ~GPUInput() { delete cc_manager_; }
    YCSB_query next() { GenerateQuery(); return queries_.back(); }
};

Batch generated_batch(unsigned n, float read_ratio) {
    WorkloadConfig c{};
    c.benchmark=YCSB;
    c.selected_cc=SILO;
    c.num_threads=8;
    c.batch_size=n;
    c.scale_factor=1;
    c.ycsb_seed=202612301;
    c.txn_dist=0.9f;
    c.read_ratio=read_ratio;
    YCSBCPUWorkload<SILOHeader> cpu_work(c,nullptr);
    c.selected_cc=SUBSTREAM;
    c.use_gpu=true;
    YCSBGPUWorkload<SUBStreamHeader> gpu_work(c,nullptr);
    ScrambledZipfianGenerator gen(0,YCSB_SF_UNIT_SIZE-1,c.txn_dist);
    CPUInput cpu(0,&cpu_work,nullptr,&gen);
    GPUInput gpu(0,&gpu_work,nullptr,&gen);
    Batch batch;
    for (unsigned t=0;t<n;++t) {
        const auto x=cpu.next(), y=gpu.next();
        require(x.write_value==y.write_value && y.txn_id==t, "mismatched value or batch ordinal");
        for (unsigned j=0;j<width;++j)
            require(x.requests[j].key==y.requests[j].key && x.requests[j].op==y.requests[j].op,
                    "mismatched generated request");
        batch.push_back(y);
    }
    return batch;
}

// One request per key within a transaction, like both production generators.
Batch make_batch(std::string test, unsigned n, unsigned phase) {
    Batch q(n);
    std::mt19937 rng(20261230 + phase);
    for (unsigned t = 0; t < n; ++t) {
        q[t].txn_id = t;
        q[t].write_value = YCSBWriteValue(phase * 100000u + t + 1);
        for (unsigned j = 0; j < width; ++j) {
            uint32_t k = 10000 + width * t + j;
            bool write = test == "write" || (test == "read10" && j != 0);
            if (test == "random") {
                // Skewed, with frequent collisions across transactions and none within.
                k = (rng() % (rng() % 3 == 0 ? 50 : 90000)) * width + j;
                write = rng() % 10 != 0;
            } else if (test == "chain" && j == 0 && t < 5) {
                k = 1000;
                write = t == 1 || t == 3;
                if (write) q[t].write_value = t == 1 ? 91 : 12;
            } else if (test == "warp" && j == 0 && t < 129) {
                k = 2000;
                write = t == 0 || t == 31 || t == 65 || t == 127;
                q[t].write_value = 217 - t;
            } else if (test == "hot" && j == 0 && t < 34) {
                k = 1000;
                write = t < 33;
                q[t].write_value = t;
            } else if (test == "cold" && j == 0 && t == 34) {
                k = 1000;
            } else if (test == "cycle" && t < 2 && j < 2) {
                k = 7 + j;
                write = t == j;
            } else if (test == "boundary" && j < 2 && t == n - 1) {
                k = j == 0 ? 0 : YCSB_SF_UNIT_SIZE - 1;
                write = true;
                q[t].write_value = 0;
            }
            q[t].requests[j] = {k, write ? YCSB_OP::UPDATE : YCSB_OP::READ, 0};
        }
    }
    return q;
}

// Independently derive LTPG conflicts from earlier access sets. Committed
// snapshot reads induce reader -> writer edges. Reject cycles and duplicate writes.
std::vector<bool> snapshot_commits(const Batch &batch) {
    std::vector<bool> accepted(batch.size());
    std::unordered_set<uint32_t> reads, writes;
    std::unordered_map<uint32_t, unsigned> writer;
    for (unsigned t = 0; t < batch.size(); ++t) {
        bool raw = false, war = false, waw = false;
        for (auto r : batch[t].requests) {
            if (r.op == YCSB_OP::READ) {
                raw |= writes.count(r.key);
                reads.insert(r.key);
            } else {
                war |= reads.count(r.key);
                waw |= !writes.insert(r.key).second;
            }
        }
        accepted[t] = !waw && !(raw && war);
        if (accepted[t]) for (auto r : batch[t].requests)
            if (r.op == YCSB_OP::UPDATE)
                require(writer.emplace(r.key, t).second, "duplicate committed writer");
    }
    std::vector<std::vector<unsigned>> next(batch.size());
    std::vector<unsigned> degree(batch.size());
    for (unsigned t = 0; t < batch.size(); ++t) if (accepted[t]) {
        for (auto r : batch[t].requests) {
            auto w = writer.find(r.key);
            if (r.op == YCSB_OP::READ && w != writer.end()) {
                next[t].push_back(w->second);
                ++degree[w->second];
            }
        }
    }
    std::queue<unsigned> ready;
    for (unsigned i=0; i<degree.size(); ++i) if (!degree[i]) ready.push(i);
    unsigned seen = 0;
    while (!ready.empty()) {
        auto i = ready.front(); ready.pop(); ++seen;
        for (auto j: next[i]) if (!--degree[j]) ready.push(j);
    }
    require(seen == batch.size(), "cycle in accepted snapshot history");
    return accepted;
}

struct GPU {
    WorkloadConfig c;
    void *db = nullptr, *handle = nullptr;
    GPU(WorkloadConfig config, std::vector<YCSB_Table> &data) : c(config) {
        init_gpu_db(c,db);
        import_ycsb_db(c,data.data(),db);
        init_gpu(c,handle);
    }
    ~GPU() { clear_gpu(c,handle); clear_gpu_db(c,db); }
    void run(Batch &batch, Slots &out, unsigned &ok, unsigned &aborted) {
        import_ycsb_queries(c,batch.data(),handle);
        run_gpu(c,handle,db);
        get_gpu_results(c,handle,ok,aborted);
        auto *result=get_gpu_ycsb_results(c,handle);
        require(result,"missing GPU results");
        std::copy_n(result,out.size(),out.data());
    }
    size_t snapshot(std::vector<YCSB_Table> &data) {
        return export_ycsb_db(c,data.data(),db);
    }
};

template<class H>
struct CPU : YCSBCpuWorker<H> {
    using YCSBCpuWorker<H>::YCSBCpuWorker;
    ~CPU() { delete this->cc_manager_; }
    void run(Batch &batch, Slots &out, unsigned &ok, unsigned &aborted) {
        for (unsigned t=0; t<batch.size(); ++t) {
            this->query_ = batch[t];
            this->cc_manager_->begin();
            require(this->RunQuery() && this->cc_manager_->commit(),"serial CPU transaction aborted");
            std::copy_n(this->slots_, width, out.data()+t*width);
            this->ResetMemoryPool();
            ++ok;
        }
        // Confirm that cancelling a successful write attempt publishes nothing.
        this->query_ = batch[0];
        this->query_.write_value = 0xffaa0123;
        for (auto &r : this->query_.requests) r.op=YCSB_OP::UPDATE;
        this->cc_manager_->begin();
        require(this->RunQuery(),"failed to stage aborted CPU write");
        this->cc_manager_->abort();
        this->ResetMemoryPool();
    }
    size_t snapshot(std::vector<YCSB_Table> &data) {
        auto *table=static_cast<YCSBDatabase<H> *>(this->db_)->tbl_ycsb_;
        for (size_t i=0;i<data.size();++i)
            data[i]=*table->get_dense_row(i).template body<YCSB_Table>();
        return 0;
    }
};

template<class Engine>
void replay(WorkloadConfig c, Engine &engine, std::vector<YCSB_Table> &data) {
    std::vector<uint32_t> expected(data.size(),7);
    unsigned phase=0;
    for (std::string test : {"read","write","read10","chain","warp","hot","cold","cycle",
                             "random","random","boundary","read","zipf10","zipf50"}) {
        ++phase;
        auto q=test=="zipf10" || test=="zipf50"
             ? generated_batch(c.batch_size,test=="zipf10" ? 0.1f : 0.5f)
             : make_batch(test,c.batch_size,phase);
        Slots out(width*q.size());
        unsigned ok=0, aborted=0;
        engine.run(q,out,ok,aborted);
        const auto host_shards=engine.snapshot(data);
        const bool snapshot=c.selected_cc==LTPG;
        const auto accept=snapshot ? snapshot_commits(q) : std::vector<bool>(q.size(),true);
        const auto start=expected;
        unsigned reads=0,updates=0,rejected=0;
        for (unsigned t=0;t<q.size();++t) {
            if (!accept[t]) ++rejected;
            for (unsigned j=0;j<width;++j) {
                const auto &r=q[t].requests[j];
                const auto &s=out[t*width+j];
                if (!accept[t]) {
                    require(s.state==YCSBState::Aborted && s.value==0,"abort leaked a result");
                } else if (r.op==YCSB_OP::READ) {
                    const auto value=(snapshot ? start : expected)[r.key];
                    require(s.state==YCSBState::Read && s.value==value,
                            test+" wrong read at "+std::to_string(t*width+j));
                    ++reads;
                } else {
                    expected[r.key]=q[t].write_value;
                    require(s.state==YCSBState::Updated && s.value==q[t].write_value,"wrong update ack");
                    ++updates;
                }
            }
        }
        require(ok+aborted==q.size() && rejected==aborted && ok*width==reads+updates,"incorrect totals");
        size_t bad=0;
        for (size_t i=0;i<data.size();++i) {
            const auto &row=data[i];
            bad+=row.Y_KEY!=i || row.txn_id!=expected[i]
                || row.Y_FIELD0[0]!=char(i%119) || row.Y_FIELD9[YCSB_FIELD_SIZE-1]!=char(1+i%119);
        }
        std::cout<<"CHECK,"<<c.selected_cc<<","<<q.size()<<","<<phase<<","<<test<<","
                 <<ok<<","<<aborted<<","<<reads<<","<<updates<<","<<bad<<","<<host_shards
                 <<","<<expected[1000]<<std::endl;
        require(!bad,test+" final state mismatch");
    }
}

template<class H>
void run_cpu(WorkloadConfig c, std::vector<YCSB_Table> &data) {
    YCSBDatabase<H> db(c);
    db.init_schema();
    db.BulkLoad(db.tbl_ycsb_,data,[](const auto &row){return row.Y_KEY;});
    db.tbl_ycsb_->prepare_dense_lookup(0);
    YCSBCPUWorkload<H> workload(c,&db);
    CPU<H> cpu(0,&workload,&db,nullptr);
    replay(c,cpu,data);
}
}

int main(int argc, char **argv) {
    try {
        require(argc==3,"usage: ycsb_check cc batch_size");
        WorkloadConfig c{};
        c.selected_cc=std::stoul(argv[1]);
        c.batch_size=std::stoul(argv[2]);
        require(c.batch_size>=129 && c.batch_size<=65536,"test size must fit generated keys");
        c.num_threads=1;
        c.scale_factor=1;
        c.benchmark=YCSB;
        c.txn_dist=0.9f;
        c.gpu_device_cnt=1;
        c.use_gpu=c.selected_cc>=LTPG;
        std::vector<YCSB_Table> data(YCSB_SF_UNIT_SIZE);
        for (uint32_t i=0; i<data.size(); ++i) {
            data[i].Y_KEY=i;
            data[i].txn_id=7;
            data[i].Y_FIELD0[0]=char(i%119);
            data[i].Y_FIELD9[YCSB_FIELD_SIZE-1]=char(1+i%119);
        }
        switch(c.selected_cc) {
            case SILO: run_cpu<SILOHeader>(c,data); break;
            case TICTOC: run_cpu<TICTOCHeader>(c,data); break;
            case NO_WAIT: run_cpu<NOWAITHeader>(c,data); break;
            case LTPG: case GACCO: case EPIC: case SUBSTREAM: {
                GPU gpu(c,data);
                replay(c,gpu,data);
                break;
            }
            default: throw std::invalid_argument("unsupported CC");
        }
    } catch (const std::exception &e) {
        std::cerr<<"YCSB validation failed: "<<e.what()<<std::endl;
        return 1;
    }
}
