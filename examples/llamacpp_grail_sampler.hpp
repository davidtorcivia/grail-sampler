#pragma once
// Native C++17 llama.cpp sampler implementing GRAIL (Geometric Riemannian Anti-Echo & Long-Horizon Decoding).
//
// Drop into a llama.cpp chain before `llama_sampler_init_dist(seed)`:
//     llama_grail_params params = llama_grail_default_params();
//     llama_sampler_chain_add(chain, llama_sampler_init_grail(vocab, params));
//     llama_sampler_chain_add(chain, llama_sampler_init_dist(seed));
//
// Compiles cleanly against upstream `llama.h` (C++17, zero external dependencies).

#include "llama.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct llama_grail_params {
    float   kl_budget                  = 0.24f;
    float   subword_min_p              = 0.02f;
    float   subword_temp               = 0.72f;
    float   flat_temp_boost            = 0.20f;
    float   hot_temp_cool              = 0.12f;
    float   tail_floor_nats            = 9.5f;
    float   anti_antithesis            = 1.0f;
    int32_t emdash_cooldown_steps      = 60;
    int32_t colon_semi_cooldown_steps  = 28;
    int32_t min_tokens_before_eos      = 0;
    bool    anti_byline_opener         = false;
    bool    use_subword_split          = true;
    bool    use_stem_anti_echo         = true;
    bool    use_thermostat             = true;
};

static inline llama_grail_params llama_grail_default_params() {
    return llama_grail_params{};
}

namespace grail_cpp {

struct vocab_tables {
    int32_t n_vocab = 0;
    llama_token eos_id = -1;
    std::vector<uint8_t> ws_mask;
    std::vector<uint8_t> ex_mask;
    std::vector<uint8_t> disc_mask;
    std::vector<uint8_t> emdash_mask;
    std::vector<uint8_t> colon_semi_mask;
    std::vector<uint8_t> nl_mask;
    std::vector<uint8_t> byline_mask;
    std::vector<uint8_t> anti_hedge_mask;
    std::vector<uint8_t> anti_semi_mask;
    std::vector<uint8_t> anti_comma_mask;
    std::vector<uint8_t> semi_punct_mask;
    std::vector<int32_t> stem5_id;
    std::vector<std::string> pieces;
    int32_t n_stems = 1;
};

static inline std::string trim_lower(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    std::string out;
    out.reserve(b - a);
    for (size_t i = a; i < b; ++i) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(s[i]))));
    }
    return out;
}

static inline bool all_alpha(const std::string & s) {
    if (s.empty()) return false;
    for (unsigned char c : s) {
        if (!std::isalpha(c)) return false;
    }
    return true;
}

static inline vocab_tables build_vocab_tables(const llama_vocab * vocab) {
    static const std::unordered_set<std::string> kFuncWords = {
        "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "at", "for", "with", "by",
        "from", "as", "is", "are", "was", "were", "be", "been", "being", "that", "this", "these",
        "those", "it", "its", "he", "she", "they", "we", "you", "i", "his", "her", "their", "our",
        "my", "your", "not", "no", "nor", "so", "if", "then", "than", "when", "while", "where",
        "which", "who", "whom", "whose", "what", "into", "onto", "over", "under", "up", "down",
        "out", "off", "about", "after", "before", "between", "through", "during", "without",
        "have", "has", "had", "do", "does", "did", "will", "would", "could", "should", "may",
        "might", "must", "can", "all", "some", "any", "each", "every", "one", "two", "more",
        "most", "other", "such", "only", "own", "same", "just", "there", "here", "also", "very",
    };
    static const std::unordered_set<std::string> kDiscourse = {
        "however", "furthermore", "moreover", "additionally", "ultimately", "interestingly",
        "notably", "crucially", "importantly", "consequently", "nevertheless", "nonetheless",
        "overall", "indeed", "meanwhile", "similarly", "conversely", "specifically", "essentially",
        "fundamentally", "significantly", "remarkably", "undoubtedly", "finally",
    };
    static const std::unordered_set<std::string> kByline = {
        "by", "posted", "published", "updated", "originally", "author", "date", "filed",
        "tags", "category", "share", "tweet", "comments", "subscribe", "answers", "views",
        "|", "##", "###", "---", "===",
    };
    static const std::unordered_set<std::string> kAntiHedge = {
        "merely", "just", "simply", "only", "solely", "exclusively", "necessarily", "about", "a", "an",
    };
    static const std::unordered_set<std::string> kAntiSemi = {
        "it", "it's", "they", "they're", "this", "that", "rather", "instead", "but",
    };
    static const std::unordered_set<std::string> kAntiComma = {
        "but", "rather", "instead", "yet", "nor",
    };

    vocab_tables t;
    t.n_vocab = llama_vocab_n_tokens(vocab);
    t.eos_id  = llama_vocab_eos(vocab);
    const size_t V = static_cast<size_t>(std::max<int32_t>(t.n_vocab, 0));

    t.ws_mask.assign(V, 0);
    t.ex_mask.assign(V, 0);
    t.disc_mask.assign(V, 0);
    t.emdash_mask.assign(V, 0);
    t.colon_semi_mask.assign(V, 0);
    t.nl_mask.assign(V, 0);
    t.byline_mask.assign(V, 0);
    t.anti_hedge_mask.assign(V, 0);
    t.anti_semi_mask.assign(V, 0);
    t.anti_comma_mask.assign(V, 0);
    t.semi_punct_mask.assign(V, 0);
    t.stem5_id.assign(V, 0);
    t.pieces.resize(V);

    std::unordered_map<std::string, int32_t> stem_map;
    char buf[256];
    for (int32_t tid = 0; tid < t.n_vocab; ++tid) {
        int32_t n = llama_token_to_piece(vocab, tid, buf, static_cast<int32_t>(sizeof(buf)), 0, false);
        std::string raw;
        if (n > 0) {
            raw.assign(buf, static_cast<size_t>(std::min<int32_t>(n, static_cast<int32_t>(sizeof(buf)))));
        }
        t.pieces[tid] = raw;
        const std::string clean = trim_lower(raw);
        const bool is_ws = raw.empty() || raw[0] == ' ' || raw[0] == '\n' || raw[0] == '\t' ||
                           !std::isalnum(static_cast<unsigned char>(raw[0]));
        t.ws_mask[tid] = is_ws ? 1 : 0;

        bool has_alpha = false;
        for (unsigned char c : clean) {
            if (std::isalpha(c)) { has_alpha = true; break; }
        }
        if (clean.empty() || !has_alpha || clean.size() <= 2 || kFuncWords.count(clean)) {
            t.ex_mask[tid] = 1;
        }
        if (all_alpha(clean) && clean.size() >= 5 && !kFuncWords.count(clean)) {
            std::string st5 = clean.substr(0, 5);
            auto it = stem_map.find(st5);
            if (it == stem_map.end()) {
                int32_t sid = t.n_stems++;
                stem_map.emplace(std::move(st5), sid);
                t.stem5_id[tid] = sid;
            } else {
                t.stem5_id[tid] = it->second;
            }
        }
        if (kDiscourse.count(clean)) t.disc_mask[tid] = 1;
        if (raw.find("\xe2\x80\x94") != std::string::npos || raw.find("--") != std::string::npos ||
            raw.find("\xe2\x80\x93") != std::string::npos) {
            t.emdash_mask[tid] = 1;
        }
        if (clean == ":" || clean == ";") t.colon_semi_mask[tid] = 1;
        if (raw.find('\n') != std::string::npos) t.nl_mask[tid] = 1;
        if (kByline.count(clean)) t.byline_mask[tid] = 1;
        if (is_ws) {
            if (kAntiHedge.count(clean)) t.anti_hedge_mask[tid] = 1;
            if (kAntiSemi.count(clean))  t.anti_semi_mask[tid]  = 1;
            if (kAntiComma.count(clean)) t.anti_comma_mask[tid] = 1;
        }
        if (clean == ";" || clean == "\xe2\x80\x94" || clean == "\xe2\x80\x93") {
            t.semi_punct_mask[tid] = 1;
        }
    }
    return t;
}

struct grail_ctx {
    llama_grail_params params;
    vocab_tables tbl;

    // Rolling state
    std::deque<float> surp_win;
    std::deque<int32_t> recent_toks;
    std::deque<int32_t> recent_stems;
    std::vector<int32_t> tok_cnt_64;
    std::vector<int32_t> stem_cnt_64;
    std::vector<int32_t> stale_tok_cnt;
    std::vector<int32_t> stale_stem_cnt;
    std::vector<float> last_base_logits;
    float last_lse = 0.0f;
    bool has_last_base = false;

    int32_t total_steps     = 0;
    int32_t sent_tok_pos    = 0;
    int32_t emdash_cool     = 0;
    int32_t colon_semi_cool = 0;
    int32_t neg_sent_age    = -1;
    bool    in_quotes       = false;
    bool    prev_was_neg    = false;
    bool    just_semi_pivot = false;
    bool    just_comma_pivot = false;

    grail_ctx(const llama_vocab * vocab, const llama_grail_params & p)
        : params(p), tbl(build_vocab_tables(vocab)) {
        reset();
    }

    void reset() {
        surp_win.clear();
        recent_toks.clear();
        recent_stems.clear();
        tok_cnt_64.assign(static_cast<size_t>(tbl.n_vocab), 0);
        stem_cnt_64.assign(static_cast<size_t>(tbl.n_stems), 0);
        stale_tok_cnt.assign(static_cast<size_t>(tbl.n_vocab), 0);
        stale_stem_cnt.assign(static_cast<size_t>(tbl.n_stems), 0);
        last_base_logits.clear();
        has_last_base = false;
        total_steps = 0;
        sent_tok_pos = 0;
        emdash_cool = 0;
        colon_semi_cool = 0;
        neg_sent_age = -1;
        in_quotes = false;
        prev_was_neg = false;
        just_semi_pivot = false;
        just_comma_pivot = false;
    }

    void accept(llama_token tok) {
        ++total_steps;
        float surp = 2.5f;
        if (has_last_base && tok >= 0 && static_cast<size_t>(tok) < last_base_logits.size()) {
            surp = last_lse - last_base_logits[static_cast<size_t>(tok)];
        }
        surp_win.push_back(surp);
        if (surp_win.size() > 64) surp_win.pop_front();

        if (tok < 0 || tok >= tbl.n_vocab) return;
        const std::string & piece = tbl.pieces[static_cast<size_t>(tok)];

        if (tbl.emdash_mask[tok]) emdash_cool = params.emdash_cooldown_steps;
        else if (emdash_cool > 0) --emdash_cool;

        if (params.colon_semi_cooldown_steps > 0) {
            if (tbl.colon_semi_mask[tok]) colon_semi_cool = params.colon_semi_cooldown_steps;
            else if (colon_semi_cool > 0) --colon_semi_cool;
        }

        int q_cnt = 0;
        for (char c : piece) if (c == '"') ++q_cnt;
        if (q_cnt % 2 == 1) in_quotes = !in_quotes;

        ++sent_tok_pos;
        const bool is_sent_end =
            piece.find('.') != std::string::npos ||
            piece.find('!') != std::string::npos ||
            piece.find('?') != std::string::npos;

        const std::string clean = trim_lower(piece);
        if (is_sent_end) {
            sent_tok_pos = 0;
            neg_sent_age = -1;
            prev_was_neg = false;
            just_semi_pivot = false;
            just_comma_pivot = false;
        } else {
            if (neg_sent_age >= 0 && tbl.ws_mask[tok]) ++neg_sent_age;
            const bool is_neg =
                clean == "not" || clean == "never" || clean == "no" || clean == "neither" ||
                clean == "hardly" || clean == "seldom" ||
                (clean.size() >= 3 && clean.compare(clean.size() - 3, 3, "n't") == 0);
            if (is_neg && tbl.ws_mask[tok]) {
                neg_sent_age = 0;
                prev_was_neg = true;
                just_semi_pivot = false;
                just_comma_pivot = false;
            } else {
                prev_was_neg = false;
                if (neg_sent_age >= 0) {
                    if (tbl.semi_punct_mask[tok]) {
                        just_semi_pivot = true;
                        just_comma_pivot = false;
                    } else if (clean == ",") {
                        just_comma_pivot = true;
                        just_semi_pivot = false;
                    } else {
                        just_semi_pivot = false;
                        just_comma_pivot = false;
                    }
                }
            }
        }

        if (!tbl.ex_mask[tok]) {
            const int32_t sid = tbl.stem5_id[tok];
            recent_toks.push_back(tok);
            recent_stems.push_back(sid);
            ++tok_cnt_64[static_cast<size_t>(tok)];
            if (sid > 0) ++stem_cnt_64[static_cast<size_t>(sid)];

            const size_t n = recent_toks.size();
            if (n > 64) {
                const int32_t left_t = recent_toks[n - 65];
                const int32_t left_s = recent_stems[n - 65];
                --tok_cnt_64[static_cast<size_t>(left_t)];
                if (left_s > 0) --stem_cnt_64[static_cast<size_t>(left_s)];
            }
            if (n > 12) {
                const int32_t enter_t = recent_toks[n - 13];
                const int32_t enter_s = recent_stems[n - 13];
                ++stale_tok_cnt[static_cast<size_t>(enter_t)];
                if (enter_s > 0) ++stale_stem_cnt[static_cast<size_t>(enter_s)];
            }
            if (n > 256) {
                const int32_t drop_t = recent_toks.front();
                const int32_t drop_s = recent_stems.front();
                recent_toks.pop_front();
                recent_stems.pop_front();
                --stale_tok_cnt[static_cast<size_t>(drop_t)];
                if (drop_s > 0) --stale_stem_cnt[static_cast<size_t>(drop_s)];
            }
        }
    }

    void apply(llama_token_data_array * cur_p) {
        if (!cur_p || cur_p->size == 0) return;

        // 1. Compute base max / logsumexp & cache for next accept() surprisal
        float z_max = -std::numeric_limits<float>::infinity();
        size_t top_idx = 0;
        for (size_t i = 0; i < cur_p->size; ++i) {
            if (cur_p->data[i].logit > z_max) {
                z_max = cur_p->data[i].logit;
                top_idx = i;
            }
        }
        if (!std::isfinite(z_max)) return;
        double sum_exp = 0.0;
        double ws_mass = 0.0;
        if (last_base_logits.size() < static_cast<size_t>(tbl.n_vocab)) {
            last_base_logits.assign(static_cast<size_t>(tbl.n_vocab), -std::numeric_limits<float>::infinity());
        }
        for (size_t i = 0; i < cur_p->size; ++i) {
            const llama_token tid = cur_p->data[i].id;
            const float z = cur_p->data[i].logit;
            if (tid >= 0 && tid < tbl.n_vocab) last_base_logits[static_cast<size_t>(tid)] = z;
            const double e = std::exp(static_cast<double>(z - z_max));
            sum_exp += e;
            if (tid >= 0 && tid < tbl.n_vocab && tbl.ws_mask[tid]) ws_mass += e;
        }
        last_lse = z_max + static_cast<float>(std::log(std::max(sum_exp, 1e-30)));
        has_last_base = true;
        ws_mass /= std::max(sum_exp, 1e-30);

        const llama_token top_tid = cur_p->data[top_idx].id;
        const bool top1_ws = (top_tid >= 0 && top_tid < tbl.n_vocab) && (tbl.ws_mask[top_tid] != 0);
        const bool suppress_eos = params.min_tokens_before_eos > 0 && total_steps < params.min_tokens_before_eos;

        // 2. Mid-word subword-continuation split: clamp tightly so words never misspell or fuse
        if (params.use_subword_split && !top1_ws && ws_mass < 0.20) {
            const float thresh = z_max + std::log(std::max(params.subword_min_p, 1e-6f));
            for (size_t i = 0; i < cur_p->size; ++i) {
                const llama_token tid = cur_p->data[i].id;
                const bool is_nl  = (tid >= 0 && tid < tbl.n_vocab && tbl.nl_mask[tid]);
                const bool is_eos = suppress_eos && (tid == tbl.eos_id);
                if (cur_p->data[i].logit < thresh || is_nl || is_eos) {
                    cur_p->data[i].logit = -std::numeric_limits<float>::infinity();
                } else {
                    cur_p->data[i].logit /= params.subword_temp;
                }
            }
            cur_p->sorted = false;
            return;
        }

        // 3. Two-sided Goldilocks surprisal thermostat
        float thermo_gain = 1.0f;
        float eff_temp    = 1.0f;
        if (params.use_thermostat && surp_win.size() >= 24) {
            double s_sum = 0.0;
            int r5 = 0;
            for (float s : surp_win) {
                s_sum += s;
                if (s > 5.0f) ++r5;
            }
            const float s_bar  = static_cast<float>(s_sum / static_cast<double>(surp_win.size()));
            const float r5_bar = static_cast<float>(r5) / static_cast<float>(surp_win.size());
            if (s_bar < 2.20f || r5_bar < 0.10f) thermo_gain = 1.35f;
            else if (s_bar > 3.25f || r5_bar > 0.195f) thermo_gain = 0.25f;
            if (params.flat_temp_boost > 0.0f && s_bar < 2.15f) {
                const float def = std::min(1.0f, std::max(0.0f, (2.15f - s_bar) / 1.15f));
                eff_temp = std::max(eff_temp, 1.0f + params.flat_temp_boost * def);
            } else if (params.hot_temp_cool > 0.0f && s_bar > 2.68f) {
                const float exc = std::min(1.0f, std::max(0.0f, (s_bar - 2.68f) / 0.65f));
                eff_temp = std::max(0.84f, 1.0f - params.hot_temp_cool * exc);
                thermo_gain = std::min(thermo_gain, std::max(0.25f, 1.0f - 0.75f * exc));
            }
        }

        // 4. Word-boundary guards + Fisher-Rao KL-bounded stem anti-echo on top-K support
        const float tail_floor = (params.tail_floor_nats > 0.0f) ? (z_max - params.tail_floor_nats)
                                                                 : -std::numeric_limits<float>::infinity();
        std::vector<float> echo_delta(cur_p->size, 0.0f);
        double mu_d = 0.0;
        double e_d2 = 0.0;
        const bool apply_echo = params.use_stem_anti_echo && !in_quotes && recent_toks.size() > 4;

        for (size_t i = 0; i < cur_p->size; ++i) {
            const llama_token tid = cur_p->data[i].id;
            if (tid < 0 || tid >= tbl.n_vocab) continue;
            if (suppress_eos && tid == tbl.eos_id) {
                cur_p->data[i].logit = -std::numeric_limits<float>::infinity();
                continue;
            }
            if (params.anti_byline_opener && total_steps < 5 && tbl.byline_mask[tid]) {
                cur_p->data[i].logit -= 5.0f;
            }
            if (emdash_cool > 0 && tbl.emdash_mask[tid]) {
                cur_p->data[i].logit -= 1.8f;
            }
            if (colon_semi_cool > 0 && !in_quotes && tbl.colon_semi_mask[tid]) {
                cur_p->data[i].logit -= 1.5f;
            }
            if (sent_tok_pos <= 1 && !in_quotes && tbl.disc_mask[tid]) {
                cur_p->data[i].logit -= 1.9f;
            }
            if (params.anti_antithesis > 0.0f && !in_quotes) {
                if (prev_was_neg && tbl.anti_hedge_mask[tid]) cur_p->data[i].logit -= 2.0f * params.anti_antithesis;
                if (neg_sent_age >= 1 && neg_sent_age <= 22 && just_semi_pivot && tbl.anti_semi_mask[tid]) {
                    cur_p->data[i].logit -= 2.6f * params.anti_antithesis;
                } else if (neg_sent_age >= 1 && neg_sent_age <= 18 && just_comma_pivot && tbl.anti_comma_mask[tid]) {
                    cur_p->data[i].logit -= 2.2f * params.anti_antithesis;
                } else if (neg_sent_age >= 1 && neg_sent_age <= 14 && tbl.semi_punct_mask[tid]) {
                    cur_p->data[i].logit -= 1.1f * params.anti_antithesis;
                }
            }
            if (apply_echo && !tbl.ex_mask[tid]) {
                const int32_t sid = tbl.stem5_id[tid];
                int32_t cv = tok_cnt_64[static_cast<size_t>(tid)];
                if (sid > 0) cv = std::max(cv, stem_cnt_64[static_cast<size_t>(sid)]);
                float d = -0.42f * std::max(0.5f, thermo_gain) * std::log1p(static_cast<float>(cv));
                if (recent_toks.size() > 12) {
                    const bool stale = stale_tok_cnt[static_cast<size_t>(tid)] > 0 ||
                                       (sid > 0 && stale_stem_cnt[static_cast<size_t>(sid)] > 0);
                    if (stale) d -= 0.75f * std::max(0.6f, thermo_gain);
                }
                echo_delta[i] = d;
                const double p_i = std::exp(static_cast<double>(cur_p->data[i].logit - last_lse));
                mu_d += p_i * static_cast<double>(d);
                e_d2 += p_i * static_cast<double>(d) * static_cast<double>(d);
            }
        }

        // Fisher-Rao trust-region scaling: Var_p(delta) <= 2 * kl_budget
        float fr_scale = 1.0f;
        if (apply_echo && params.kl_budget > 0.0f) {
            const double var_d = std::max(0.0, e_d2 - mu_d * mu_d);
            const double radius = std::sqrt(2.0 * static_cast<double>(params.kl_budget));
            const double norm_d = std::sqrt(var_d);
            if (norm_d > radius && norm_d > 1e-8) {
                fr_scale = static_cast<float>(radius / norm_d);
            }
        }

        const float inv_t = 1.0f / std::max(eff_temp, 0.5f);
        for (size_t i = 0; i < cur_p->size; ++i) {
            float z = cur_p->data[i].logit;
            if (!std::isfinite(z)) continue;
            if (echo_delta[i] != 0.0f) z += fr_scale * echo_delta[i];
            if (z < tail_floor) {
                cur_p->data[i].logit = -std::numeric_limits<float>::infinity();
            } else {
                cur_p->data[i].logit = z * inv_t;
            }
        }
        cur_p->sorted = false;
    }
};

static const char * grail_name(const llama_sampler * /*smpl*/) { return "grail"; }

static void grail_accept(llama_sampler * smpl, llama_token token) {
    static_cast<grail_ctx *>(smpl->ctx)->accept(token);
}

static void grail_apply(llama_sampler * smpl, llama_token_data_array * cur_p) {
    static_cast<grail_ctx *>(smpl->ctx)->apply(cur_p);
}

static void grail_reset(llama_sampler * smpl) {
    static_cast<grail_ctx *>(smpl->ctx)->reset();
}

static void grail_free(llama_sampler * smpl) {
    delete static_cast<grail_ctx *>(smpl->ctx);
}

static llama_sampler * grail_clone(const llama_sampler * smpl);

static llama_sampler_i make_grail_iface() {
    llama_sampler_i iface{};
    iface.name   = grail_name;
    iface.accept = grail_accept;
    iface.apply  = grail_apply;
    iface.reset  = grail_reset;
    iface.clone  = grail_clone;
    iface.free   = grail_free;
    return iface;
}

static llama_sampler_i grail_iface = make_grail_iface();

static llama_sampler * grail_clone(const llama_sampler * smpl) {
    const auto * src = static_cast<const grail_ctx *>(smpl->ctx);
    return llama_sampler_init(&grail_iface, new grail_ctx(*src));
}

} // namespace grail_cpp

static inline llama_sampler * llama_sampler_init_grail(
    const llama_vocab * vocab,
    const llama_grail_params & params = llama_grail_default_params()) {
    return llama_sampler_init(&grail_cpp::grail_iface, new grail_cpp::grail_ctx(vocab, params));
}
