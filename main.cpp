#include <torch/torch.h>
#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <sstream>

class MNISTDataset : public torch::data::Dataset<MNISTDataset> {
    torch::Tensor images, labels;
public:
    MNISTDataset(std::string file_path) {
        std::vector<float> all_images; std::vector<int> all_labels;
        std::ifstream file(file_path); std::string line;
        std::getline(file, line);
        while (std::getline(file, line)) {
            std::stringstream ss(line); std::string value;
            int col = 0;
            while (std::getline(ss, value, ',')) {
                if (col == 0) all_labels.push_back(std::stoi(value));
                else all_images.push_back(std::stof(value) / 255.0f);
                col++;
            }
        }
        images = torch::tensor(all_images).view({-1, 784});
        labels = torch::tensor(all_labels, torch::kInt64);
    }
    torch::data::Example<> get(size_t index) override { return {images[index], labels[index]}; }
    torch::optional<size_t> size() const override { return images.size(0); }
};

struct Net : torch::nn::Module {
    torch::nn::Linear fc1{784, 128}, fc2{128, 64}, fc3{64, 10};
    Net() {
        register_module("fc1", fc1); register_module("fc2", fc2); register_module("fc3", fc3);
    }
    torch::Tensor forward(torch::Tensor x) {
        x = torch::relu(fc1->forward(x));
        x = torch::relu(fc2->forward(x));
        return torch::log_softmax(fc3->forward(x), 1);
    }
};

int main() {
    // 1. NAČÍTANIE
    MNISTDataset ds("C:/Users/zelen/CLionProjects/untitled2/mnist_train.csv");
    auto model = std::make_shared<Net>();
    torch::optim::SGD optimizer(model->parameters(), 0.01);

    // 2. TRÉNING
    std::cout << "Trenujem model..." << std::endl;
    for (int epoch = 1; epoch <= 20; ++epoch) {
        for (size_t i = 0; i + 64 < *ds.size(); i += 64) {
            std::vector<torch::Tensor> imgs, lbls;
            for(size_t j = 0; j < 64; ++j) {
                auto ex = ds.get(i + j);
                imgs.push_back(ex.data); lbls.push_back(ex.target);
            }
            auto data = torch::stack(imgs);
            auto target = torch::stack(lbls);

            optimizer.zero_grad();
            auto output = model->forward(data);
            auto loss = torch::nll_loss(output, target);
            loss.backward();
            optimizer.step();
        }
        std::cout << "Epoch " << epoch << " dokoncena." << std::endl;
    }

    // 3. ULOŽENIE MODELU
    torch::save(model, "model.pt");
    std::cout << "Model ulozeny do model.pt" << std::endl;

    // 4. TEST SO SKÓRE
    model->eval();
    auto test_ex = ds.get(0);
    auto output = model->forward(test_ex.data.unsqueeze(0));
    auto probs = torch::exp(output);

    auto pred = output.argmax(1);

    std::cout << "Predpoved: " << pred.item<int>() << std::endl;
    std::cout << "Skutocnost: " << test_ex.target.item<int>() << std::endl;
    std::cout << "Pravdepodobnost modelu: " << probs[0][pred.item<int>()].item<float>() * 100 << "%" << std::endl;

    return 0;
}