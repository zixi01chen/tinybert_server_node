#include <iostream>
#include <chrono>
#include <cstring>
#include <cmath>
#include <limits>
#include <vector>

#include <fstream>
#include <unordered_map>
#include <string>
#include <sstream>

#include <sys/socket.h>
#include <arpa/inet.h>
#include <unistd.h>

#include <rapidjson/document.h>
#include <rapidjson/istreamwrapper.h>

#include "httplib.h"
#include "json.hpp"

using json = nlohmann::json;

#include "dnn/hb_dnn.h"
#include "dnn/hb_sys.h"

class BertTokenizerCPP {
public:
    BertTokenizerCPP(const std::string& vocab_path) {
        load_vocab(vocab_path + "/vocab.txt");
    }

    std::vector<int> encode(const std::string& text, int max_len = 128)
    {
        std::vector<std::string> tokens;

        tokens.push_back("[CLS]");

        auto word_tokens = tokenize(text);

        size_t limit = static_cast<size_t>(max_len - 2);

        size_t n = std::min(word_tokens.size(), limit);

        for (size_t i = 0; i < n; ++i)
            tokens.push_back(word_tokens[i]);

        tokens.push_back("[SEP]");

        return convert_tokens_to_ids(tokens);
    }

private:

    std::unordered_map<std::string,int> vocab;
    int unk_id = 100; // usually [UNK]

    void load_vocab(const std::string& vocab_file)
    {
        std::ifstream fin(vocab_file);
        std::string line;

        int id = 0;
        while (std::getline(fin,line))
        {
            vocab[line] = id;

            if(line == "[UNK]")
                unk_id = id;

            id++;
        }
    }

    // 简化版 tokenize（适用于中文 TinyBERT）
    std::vector<std::string> tokenize(const std::string& text)
    {
        std::vector<std::string> tokens;

        for(size_t i=0;i<text.size();)
        {
            unsigned char c = text[i];

            // ASCII
            if(c < 128)
            {
                tokens.push_back(std::string(1,c));
                i++;
            }
            else
            {
                // UTF8 Chinese char (3 bytes)
                tokens.push_back(text.substr(i,3));
                i+=3;
            }
        }

        return wordpiece(tokens);
    }

    // WordPiece
    std::vector<std::string> wordpiece(const std::vector<std::string>& tokens)
    {
        std::vector<std::string> output;

        for(auto& token : tokens)
        {
            if(vocab.count(token))
            {
                output.push_back(token);
                continue;
            }

            bool is_bad=false;

            size_t start=0;

            while(start < token.size())
            {
                size_t end = token.size();
                std::string cur;

                bool found=false;

                while(start<end)
                {
                    std::string sub = token.substr(start,end-start);

                    if(start>0)
                        sub = "##"+sub;

                    if(vocab.count(sub))
                    {
                        cur=sub;
                        found=true;
                        break;
                    }

                    end--;
                }

                if(!found)
                {
                    is_bad=true;
                    break;
                }

                output.push_back(cur);

                start=end;
            }

            if(is_bad)
                output.push_back("[UNK]");
        }

        return output;
    }

    std::vector<int> convert_tokens_to_ids(const std::vector<std::string>& tokens)
    {
        std::vector<int> ids;

        for(auto& t : tokens)
        {
            auto it = vocab.find(t);

            if(it!=vocab.end())
                ids.push_back(it->second);
            else
                ids.push_back(unk_id);
        }

        return ids;
    }
};

class IntentLabelMap
{
public:
    bool load(const std::string& json_path)
    {
        std::ifstream ifs(json_path);
        if (!ifs.is_open())
        {
            std::cerr << "Failed to open json file\n";
            return false;
        }

        rapidjson::IStreamWrapper isw(ifs);
        rapidjson::Document doc;
        doc.ParseStream(isw);

        if (!doc.IsObject())
        {
            std::cerr << "Invalid json format\n";
            return false;
        }

        // 先确定最大ID
        int max_id = 0;
        for (auto it = doc.MemberBegin(); it != doc.MemberEnd(); ++it)
        {
            int id = std::stoi(it->value.GetString());
            if (id > max_id)
                max_id = id;
        }

        id2label.resize(max_id + 1);

        // 填充
        for (auto it = doc.MemberBegin(); it != doc.MemberEnd(); ++it)
        {
            std::string label = it->name.GetString();
            int id = std::stoi(it->value.GetString());

            id2label[id] = label;
        }

        return true;
    }

    const std::string& get_label(int id) const
    {
        static const std::string unknown = "unknown";

        if (id >= 0 && id < static_cast<int>(id2label.size()))
            return id2label[id];

        return unknown;
    }

private:
    std::vector<std::string> id2label;
};

float quanti_shift(int32_t data, uint32_t shift) {
  return static_cast<float>(data) / static_cast<float>(1 << shift);
}

float quanti_scale(int8_t data, float scale) { return static_cast<float>(data) * scale; }

int main(int argc, char **argv) {

  BertTokenizerCPP tokenizer("./chinese_tinybert_4L_sft");

  // 第一步加载模型
  hbPackedDNNHandle_t packed_dnn_handle;
  const char* model_file_name= "config/model_int32.bin";
  hbDNNInitializeFromFiles(&packed_dnn_handle, &model_file_name, 1);

  // 第二步获取模型名称
  const char **model_name_list;
  int model_count = 0;
  hbDNNGetModelNameList(&model_name_list, &model_count, packed_dnn_handle);

  // 第三步获取dnn_handle
  hbDNNHandle_t dnn_handle;
  hbDNNGetModelHandle(&dnn_handle, packed_dnn_handle, model_name_list[0]);

  IntentLabelMap label_map;
  label_map.load("config/label_map.json");

  httplib::Server server;

  server.Post("/infer", [&](const httplib::Request &req,
                            httplib::Response &res) 
  {
    try {
      json body = json::parse(req.body);
      std::string text = body["text"];

      std::cout << "订阅输入: "  << text << std::endl;

      // 程序开始
      auto start = std::chrono::high_resolution_clock::now();

      std::vector<int> ids = tokenizer.encode(text);
      
      std::vector<hbDNNTensor> input_dnn_tensors;

      // 第四步准备输入数据
      int input_count;
      hbDNNGetInputCount(&input_count, dnn_handle);


      // 输入 1
      hbDNNTensor input3;
      hbDNNTensorProperties input_properties3;
      hbDNNGetInputTensorProperties(&input_properties3, dnn_handle, 2);
      int yuv_length = input_properties3.alignedByteSize;
      input3.properties = input_properties3;
      auto &mem3 = input3.sysMem[0];

      hbSysAllocCachedMem(&mem3, yuv_length);
      std::vector<int32_t> vec3(input_properties3.alignedShape.dimensionSize[3], 0);  // 长度128，全部初始化为0
      size_t bytes3 = vec3.size() * sizeof(int);
      for (size_t i = 0; i < ids.size(); i++) {
        vec3[i] = 1;
      }

      // 先清零避免垃圾值
      memset(mem3.virAddr, 0, yuv_length);
      // 拷贝vector数据
      memcpy(mem3.virAddr, vec3.data(),
            std::min(bytes3, (size_t)yuv_length));
      hbSysFlushMem(&mem3, HB_SYS_MEM_CACHE_CLEAN);
      input_dnn_tensors.push_back(input3);

      // 输入 2
      hbDNNTensor input2;
      hbDNNTensorProperties input_properties2;
      hbDNNGetInputTensorProperties(&input_properties2, dnn_handle, 1);
      input2.properties = input_properties2;
      auto &mem2 = input2.sysMem[0];

      hbSysAllocCachedMem(&mem2, yuv_length);
      std::vector<int32_t> vec2(input_properties3.alignedShape.dimensionSize[3], 0);  // 长度128，全部初始化为0
      size_t bytes2 = vec2.size() * sizeof(int);
      for (size_t i = 0; i < ids.size(); i++) {
        vec2[i] = ids[i];
      }

      // 先清零避免垃圾值
      memset(mem2.virAddr, 0, yuv_length);
      // 拷贝vector数据
      memcpy(mem2.virAddr, vec2.data(),
            std::min(bytes2, (size_t)yuv_length));
      hbSysFlushMem(&mem2, HB_SYS_MEM_CACHE_CLEAN);
      input_dnn_tensors.push_back(input2);

      // 输入 3
      hbDNNTensor input;
      hbDNNTensorProperties input_properties;
      hbDNNGetInputTensorProperties(&input_properties, dnn_handle, 0);
      input.properties = input_properties;
      auto &mem = input.sysMem[0];
      hbSysAllocCachedMem(&mem, yuv_length);
      memset(mem.virAddr, 0, yuv_length);
      hbSysFlushMem(&mem, HB_SYS_MEM_CACHE_CLEAN);
      input_dnn_tensors.push_back(input);


      // 第五步准备模型输出数据的空间
      int output_count;
      hbDNNGetOutputCount(&output_count, dnn_handle);
      hbDNNTensor *output = new hbDNNTensor[output_count];
      for (int i = 0; i < output_count; i++) {
        hbDNNTensorProperties &output_properties = output[i].properties;
        hbDNNGetOutputTensorProperties(&output_properties, dnn_handle, i);
        int out_aligned_size = output_properties.alignedByteSize;
        hbSysMem &mem = output[i].sysMem[0];
        hbSysAllocCachedMem(&mem, out_aligned_size);
      }

      // 第六步推理模型
      hbDNNTaskHandle_t task_handle = nullptr;
      hbDNNInferCtrlParam infer_ctrl_param;
      HB_DNN_INITIALIZE_INFER_CTRL_PARAM(&infer_ctrl_param);
      hbDNNInfer(&task_handle,
                  &output,
                  input_dnn_tensors.data(),
                  dnn_handle,
                  &infer_ctrl_param);

      // 第七步等待任务结束
      hbDNNWaitTaskDone(task_handle, 0);
      //第八步解析模型输出，例子就获取mobilenetv1的top1分类

      hbSysFlushMem(&(output->sysMem[0]), HB_SYS_MEM_CACHE_INVALIDATE);
      int8_t *data = reinterpret_cast< int8_t *>(output->sysMem[0].virAddr);

      auto properties = output->properties;
      int offset = properties.stride[3];
      int class_num = properties.validShape.dimensionSize[3];
      float scaledata = properties.scale.scaleData[0];

      int max_prob_type_id = -1;
      float max_logit = -std::numeric_limits<float>::infinity();

      // =====================
      // 1️⃣ 找最大 logit
      // =====================
      for (int i = 0; i < class_num; ++i) {

          float score = 0.0f;

          if (properties.quantiType == SCALE) {
              score = quanti_scale(data[i * offset], scaledata);
          }

          if (score > max_logit) {
              max_logit = score;
              max_prob_type_id = i;
          }
      }

      // =====================
      // 2️⃣ 计算 softmax 分母
      // =====================
      float sum_exp = 0.0f;

      for (int i = 0; i < class_num; ++i) {

          float score = 0.0f;

          if (properties.quantiType == SCALE) {
              score = quanti_scale(data[i * offset], scaledata);
          }

          sum_exp += std::exp(score - max_logit);
      }

      // =====================
      // 3️⃣ 计算最终置信度
      // =====================
      float max_prob = 1.0f / sum_exp;

      std::string result_label = label_map.get_label(max_prob_type_id);

      auto end = std::chrono::high_resolution_clock::now();

      auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

      std::cout << "预测结果: "
                << result_label
                << " 置信度: " << max_prob
                << std::endl;
      
      std::cout << "耗时: " << duration.count() << " ms" << std::endl;

      // 释放任务
      hbDNNReleaseTask(task_handle);
      
      // 释放内存
      for(int i = 0; i < input_count; i++) {
        hbSysFreeMem(&(input_dnn_tensors[i].sysMem[0]));
      }
      hbSysFreeMem(&(output->sysMem[0]));

      json result;
      result["id"] = max_prob_type_id;
      result["label"] = result_label;
      result["confidence"] = max_prob;

      res.set_content(result.dump() + "\n", "application/json");
    }
    catch (...)
    {
      res.status = 400;
      res.set_content("bad request", "text/plain");
    }
  });


  std::cout << "HTTP Server start at 0.0.0.0:10000\n";

  server.listen("0.0.0.0", 10000);

  // 释放模型
  hbDNNRelease(packed_dnn_handle);

  return 0;
}
