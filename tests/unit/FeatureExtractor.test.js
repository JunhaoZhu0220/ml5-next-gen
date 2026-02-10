/**
 * @license
 * Copyright (c) 2018-2024 ml5
 * This software is released under the ml5.js License.
 * https://github.com/ml5js/ml5-next-gen/blob/main/LICENSE.md
 */

// Polyfill for OffscreenCanvas in jsdom
if (typeof global.OffscreenCanvas === "undefined") {
  global.OffscreenCanvas = class OffscreenCanvas {
    constructor(width, height) {
      this.width = width;
      this.height = height;
    }
    getContext() {
      return {};
    }
  };
}

// Polyfill for FileList in jsdom
if (typeof global.FileList === "undefined") {
  global.FileList = class FileList {};
}

import * as tf from "@tensorflow/tfjs";

jest.mock("@tensorflow/tfjs", () => {
  const actualTf = jest.requireActual("@tensorflow/tfjs");
  return {
    ...actualTf,
    loadGraphModel: jest.fn(),
    loadLayersModel: jest.fn(),
    ready: jest.fn().mockResolvedValue(undefined),
    io: {
      browserFiles: jest.fn().mockReturnValue({}),
    },
  };
});

jest.mock("axios", () => ({
  get: jest.fn(),
}));

jest.mock("../../src/utils/io", () => ({
  saveBlob: jest.fn().mockResolvedValue(undefined),
}));

// Mock URL.createObjectURL for Node environment
global.URL.createObjectURL = jest.fn(() => "blob:mock-url");

import Mobilenet from "../../src/FeatureExtractor/Mobilenet";
import axios from "axios";

describe("FeatureExtractor (Mobilenet)", () => {
  let mockGraphModel;
  let mockCustomModel;
  let mockFeatureTensor;
  let warnSpy;

  beforeEach(() => {
    jest.clearAllMocks();
    warnSpy = jest.spyOn(console, "warn").mockImplementation();

    mockFeatureTensor = {
      dispose: jest.fn(),
      dataSync: jest
        .fn()
        .mockReturnValue(new Float32Array([0.1, 0.2, 0.3, 0.4])),
    };

    const mockPredictionTensor = {
      dispose: jest.fn(),
      dataSync: jest.fn().mockReturnValue(new Float32Array([0.7, 0.3])),
    };

    mockGraphModel = {
      predict: jest.fn().mockReturnValue(mockFeatureTensor),
    };

    mockCustomModel = {
      predict: jest.fn().mockReturnValue(mockPredictionTensor),
      fit: jest.fn().mockResolvedValue({}),
      save: jest.fn().mockResolvedValue({}),
      compile: jest.fn(),
      add: jest.fn(),
      dispose: jest.fn(),
    };

    tf.loadGraphModel.mockResolvedValue(mockGraphModel);
    tf.loadLayersModel.mockResolvedValue(mockCustomModel);
  });

  afterEach(() => {
    warnSpy.mockRestore();
  });

  describe("constructor and initialization", () => {
    it("uses default values when no options provided", async () => {
      const fe = new Mobilenet();
      await fe.ready;

      expect(fe.config.task).toBe("classification");
      expect(fe.config.version).toBe(1);
      expect(fe.config.alpha).toBe(1.0);
      expect(fe.config.epochs).toBe(20);
      expect(fe.config.hiddenUnits).toBe(100);
    });

    it("accepts task option for classification", async () => {
      const fe = new Mobilenet({ task: "classification" });
      await fe.ready;

      expect(fe.config.task).toBe("classification");
    });

    it("accepts task option for regression", async () => {
      const fe = new Mobilenet({ task: "regression" });
      await fe.ready;

      expect(fe.config.task).toBe("regression");
    });

    it("falls back to classification for invalid task", async () => {
      const fe = new Mobilenet({ task: "invalid" });
      await fe.ready;

      expect(fe.config.task).toBe("classification");
      expect(warnSpy).toHaveBeenCalled();
    });

    it("accepts custom options", async () => {
      const fe = new Mobilenet({ epochs: 50, hiddenUnits: 200 });
      await fe.ready;

      expect(fe.config.epochs).toBe(50);
      expect(fe.config.hiddenUnits).toBe(200);
    });

    it("initializes labelIndex as empty array", () => {
      const fe = new Mobilenet();
      expect(fe.labelIndex).toEqual([]);
    });

    it("initializes trainingData as empty array", () => {
      const fe = new Mobilenet();
      expect(fe.trainingData).toEqual([]);
    });

    it("initializes isTrained as false", () => {
      const fe = new Mobilenet();
      expect(fe.isTrained).toBe(false);
    });

    it("supports callback on initialization", async () => {
      const callback = jest.fn();
      const fe = new Mobilenet({}, callback);
      await fe.ready;

      expect(callback).toHaveBeenCalled();
    });

    it("returns promise from ready property", async () => {
      const fe = new Mobilenet();

      expect(fe.ready).toBeInstanceOf(Promise);
      await fe.ready;
    });

    it("loads MobileNet graph model on initialization", async () => {
      const fe = new Mobilenet();
      await fe.ready;

      expect(tf.loadGraphModel).toHaveBeenCalled();
      expect(fe.graphModel).toBe(mockGraphModel);
    });

    it("does not have classification() or regression() methods", async () => {
      const fe = new Mobilenet();
      await fe.ready;

      expect(fe.classification).toBeUndefined();
      expect(fe.regression).toBeUndefined();
    });
  });

  describe("addImage", () => {
    it("throws if image is missing", async () => {
      const fe = new Mobilenet();
      await fe.ready;

      await expect(fe.addImage(null, "cat")).rejects.toThrow(
        /requires an image as the first argument/
      );
    });

    it("throws if image is undefined", async () => {
      const fe = new Mobilenet();
      await fe.ready;

      await expect(fe.addImage(undefined, "cat")).rejects.toThrow(
        /requires an image as the first argument/
      );
    });

    it("throws if label is missing", async () => {
      const fe = new Mobilenet();
      await fe.ready;

      const mockCanvas = document.createElement("canvas");
      mockCanvas.width = 224;
      mockCanvas.height = 224;

      await expect(fe.addImage(mockCanvas)).rejects.toThrow(
        /requires a label as the second argument/
      );
    });

    it("throws if regression label is not a number", async () => {
      const fe = new Mobilenet({ task: "regression" });
      await fe.ready;

      const mockCanvas = document.createElement("canvas");
      mockCanvas.width = 224;
      mockCanvas.height = 224;

      await expect(fe.addImage(mockCanvas, "not-a-number")).rejects.toThrow(
        /label must be a number/
      );
    });

    it("auto-detects labels for classification", async () => {
      const fe = new Mobilenet({ task: "classification" });
      await fe.ready;
      // Mock extractFeatures to avoid real tf operations on canvas
      fe.extractFeatures = jest.fn().mockResolvedValue(mockFeatureTensor);

      const mockCanvas = document.createElement("canvas");

      await fe.addImage(mockCanvas, "cat");
      expect(fe.labelIndex).toEqual(["cat"]);

      await fe.addImage(mockCanvas, "dog");
      expect(fe.labelIndex).toEqual(["cat", "dog"]);

      // Duplicate label should not be added again
      await fe.addImage(mockCanvas, "cat");
      expect(fe.labelIndex).toEqual(["cat", "dog"]);
    });

    it("accumulates training data", async () => {
      const fe = new Mobilenet({ task: "classification" });
      await fe.ready;
      fe.extractFeatures = jest.fn().mockResolvedValue(mockFeatureTensor);

      const mockCanvas = document.createElement("canvas");

      await fe.addImage(mockCanvas, "cat");
      await fe.addImage(mockCanvas, "dog");

      expect(fe.trainingData.length).toBe(2);
    });

    it("stores value for regression task", async () => {
      const fe = new Mobilenet({ task: "regression" });
      await fe.ready;
      fe.extractFeatures = jest.fn().mockResolvedValue(mockFeatureTensor);

      const mockCanvas = document.createElement("canvas");

      await fe.addImage(mockCanvas, 0.5);

      expect(fe.trainingData[0].value).toBe(0.5);
    });

    it("returns label and featuresLength", async () => {
      const fe = new Mobilenet({ task: "classification" });
      await fe.ready;
      fe.extractFeatures = jest.fn().mockResolvedValue(mockFeatureTensor);

      const mockCanvas = document.createElement("canvas");

      const result = await fe.addImage(mockCanvas, "cat");

      expect(result.label).toBe("cat");
      expect(result.featuresLength).toBe(4);
    });
  });

  describe("train", () => {
    it("throws if no training data", async () => {
      const fe = new Mobilenet();
      await fe.ready;

      await expect(fe.train()).rejects.toThrow(/No training data/);
    });

    it("throws if classifier has less than 2 labels", async () => {
      const fe = new Mobilenet({ task: "classification" });
      await fe.ready;
      fe.trainingData = [
        { features: new Float32Array([0.1, 0.2]), label: "cat" },
      ];
      fe.labelIndex = ["cat"];

      await expect(fe.train()).rejects.toThrow(/at least 2 different labels/);
    });

    it("creates customModel after training with sufficient data", async () => {
      const fe = new Mobilenet({ task: "classification" });
      await fe.ready;
      fe.trainingData = [
        { features: new Float32Array([0.1, 0.2, 0.3, 0.4]), label: "cat" },
        { features: new Float32Array([0.5, 0.6, 0.7, 0.8]), label: "dog" },
      ];
      fe.labelIndex = ["cat", "dog"];

      await fe.train();

      expect(fe.customModel).toBeDefined();
      expect(fe.isTrained).toBe(true);
    });

    it("calls onEpochEnd callback during training", async () => {
      const fe = new Mobilenet({ task: "classification" });
      await fe.ready;
      fe.trainingData = [
        { features: new Float32Array([0.1, 0.2, 0.3, 0.4]), label: "cat" },
        { features: new Float32Array([0.5, 0.6, 0.7, 0.8]), label: "dog" },
      ];
      fe.labelIndex = ["cat", "dog"];

      const whileTrainingCb = jest.fn();
      const finishedCb = jest.fn();

      await fe.train(whileTrainingCb, finishedCb);

      expect(finishedCb).toHaveBeenCalled();
    });

    it("supports single callback signature: train(callback)", async () => {
      const fe = new Mobilenet({ task: "classification" });
      await fe.ready;
      fe.trainingData = [
        { features: new Float32Array([0.1, 0.2, 0.3, 0.4]), label: "cat" },
        { features: new Float32Array([0.5, 0.6, 0.7, 0.8]), label: "dog" },
      ];
      fe.labelIndex = ["cat", "dog"];

      const callback = jest.fn();
      await fe.train(callback);

      expect(callback).toHaveBeenCalled();
    });

    it("trains regression model", async () => {
      const fe = new Mobilenet({ task: "regression" });
      await fe.ready;
      fe.trainingData = [
        { features: new Float32Array([0.1, 0.2, 0.3, 0.4]), value: 0.5 },
        { features: new Float32Array([0.5, 0.6, 0.7, 0.8]), value: 1.0 },
      ];

      await fe.train();

      expect(fe.customModel).toBeDefined();
      expect(fe.isTrained).toBe(true);
    });

    it("disposes previous model on retrain", async () => {
      const fe = new Mobilenet({ task: "classification" });
      await fe.ready;
      fe.trainingData = [
        { features: new Float32Array([0.1, 0.2, 0.3, 0.4]), label: "cat" },
        { features: new Float32Array([0.5, 0.6, 0.7, 0.8]), label: "dog" },
      ];
      fe.labelIndex = ["cat", "dog"];

      fe.customModel = mockCustomModel;

      await fe.train();

      expect(mockCustomModel.dispose).toHaveBeenCalled();
    });
  });

  describe("classify", () => {
    it("throws if task is regression", async () => {
      const fe = new Mobilenet({ task: "regression" });
      await fe.ready;
      fe.customModel = mockCustomModel;

      const mockCanvas = document.createElement("canvas");
      mockCanvas.width = 224;
      mockCanvas.height = 224;

      await expect(fe.classify(mockCanvas)).rejects.toThrow(
        /Use predict\(\) instead/
      );
    });

    it("throws if model not trained", async () => {
      const fe = new Mobilenet({ task: "classification" });
      await fe.ready;

      const mockCanvas = document.createElement("canvas");
      mockCanvas.width = 224;
      mockCanvas.height = 224;

      await expect(fe.classify(mockCanvas)).rejects.toThrow(
        /Call train\(\) before classify\(\)/
      );
    });

    it("throws if image is missing", async () => {
      const fe = new Mobilenet({ task: "classification" });
      await fe.ready;
      fe.customModel = mockCustomModel;

      await expect(fe.classify(null)).rejects.toThrow(
        /requires an image as the first argument/
      );
    });

    it("returns sorted results with label and confidence", async () => {
      const fe = new Mobilenet({ task: "classification" });
      await fe.ready;
      fe.customModel = mockCustomModel;
      fe.labelIndex = ["cat", "dog"];
      fe.extractFeatures = jest.fn().mockResolvedValue(mockFeatureTensor);

      const mockCanvas = document.createElement("canvas");

      const results = await fe.classify(mockCanvas);

      expect(results).toHaveLength(2);
      expect(results[0]).toHaveProperty("label");
      expect(results[0]).toHaveProperty("confidence");
      expect(results[0].confidence).toBeGreaterThanOrEqual(
        results[1].confidence
      );
    });
  });

  describe("predict", () => {
    it("throws if task is classification", async () => {
      const fe = new Mobilenet({ task: "classification" });
      await fe.ready;
      fe.customModel = mockCustomModel;

      const mockCanvas = document.createElement("canvas");
      mockCanvas.width = 224;
      mockCanvas.height = 224;

      await expect(fe.predict(mockCanvas)).rejects.toThrow(
        /Use classify\(\) instead/
      );
    });

    it("throws if model not trained", async () => {
      const fe = new Mobilenet({ task: "regression" });
      await fe.ready;

      const mockCanvas = document.createElement("canvas");
      mockCanvas.width = 224;
      mockCanvas.height = 224;

      await expect(fe.predict(mockCanvas)).rejects.toThrow(
        /Call train\(\) before predict\(\)/
      );
    });

    it("throws if image is missing", async () => {
      const fe = new Mobilenet({ task: "regression" });
      await fe.ready;
      fe.customModel = mockCustomModel;

      await expect(fe.predict(null)).rejects.toThrow(
        /requires an image as the first argument/
      );
    });

    it("returns array with value property", async () => {
      const fe = new Mobilenet({ task: "regression" });
      await fe.ready;
      fe.customModel = mockCustomModel;
      fe.extractFeatures = jest.fn().mockResolvedValue(mockFeatureTensor);

      const mockCanvas = document.createElement("canvas");

      const results = await fe.predict(mockCanvas);

      expect(results).toHaveLength(1);
      expect(results[0]).toHaveProperty("value");
      expect(typeof results[0].value).toBe("number");
    });
  });

  describe("save", () => {
    it("throws if model not trained", async () => {
      const fe = new Mobilenet();
      await fe.ready;

      await expect(fe.save()).rejects.toThrow(/No trained model/);
    });

    it("calls customModel.save with correct path", async () => {
      const fe = new Mobilenet({ task: "classification" });
      await fe.ready;
      fe.customModel = mockCustomModel;
      fe.labelIndex = ["cat", "dog"];

      global.Blob = jest.fn().mockImplementation((content, options) => ({
        content,
        options,
      }));

      await fe.save("my-model");

      expect(mockCustomModel.save).toHaveBeenCalledWith("downloads://my-model");
    });

    it("uses default name if not provided", async () => {
      const fe = new Mobilenet();
      await fe.ready;
      fe.customModel = mockCustomModel;
      fe.labelIndex = [];

      global.Blob = jest.fn().mockImplementation((content, options) => ({
        content,
        options,
      }));

      await fe.save();

      expect(mockCustomModel.save).toHaveBeenCalledWith(
        "downloads://featureExtractor-model"
      );
    });

    it("supports callback parameter", async () => {
      const fe = new Mobilenet();
      await fe.ready;
      fe.customModel = mockCustomModel;
      fe.labelIndex = [];

      global.Blob = jest.fn().mockImplementation((content, options) => ({
        content,
        options,
      }));

      const callback = jest.fn();
      await fe.save(callback);

      expect(callback).toHaveBeenCalled();
    });

    it("supports flexible signature: save(name, callback)", async () => {
      const fe = new Mobilenet();
      await fe.ready;
      fe.customModel = mockCustomModel;
      fe.labelIndex = [];

      global.Blob = jest.fn().mockImplementation((content, options) => ({
        content,
        options,
      }));

      const callback = jest.fn();
      await fe.save("my-model", callback);

      expect(callback).toHaveBeenCalled();
      expect(mockCustomModel.save).toHaveBeenCalledWith("downloads://my-model");
    });

    it("saves task and labelIndex in metadata", async () => {
      const fe = new Mobilenet({ task: "classification" });
      await fe.ready;
      fe.customModel = mockCustomModel;
      fe.labelIndex = ["cat", "dog"];

      let savedMetadata;
      global.Blob = jest.fn().mockImplementation((content) => {
        savedMetadata = JSON.parse(content[0]);
        return { content };
      });

      await fe.save("my-model");

      expect(savedMetadata.task).toBe("classification");
      expect(savedMetadata.labelIndex).toEqual(["cat", "dog"]);
    });
  });

  describe("load", () => {
    it("loads model from URL string", async () => {
      const fe = new Mobilenet();
      await fe.ready;

      axios.get.mockResolvedValue({
        data: {
          labelIndex: ["cat", "dog"],
          task: "classification",
        },
      });

      await fe.load("https://example.com/model.json");

      expect(tf.loadLayersModel).toHaveBeenCalledWith(
        "https://example.com/model.json"
      );
      expect(fe.isTrained).toBe(true);
      expect(fe.labelIndex).toEqual(["cat", "dog"]);
      expect(fe.config.task).toBe("classification");
    });

    it("sets isTrained to true after loading", async () => {
      const fe = new Mobilenet();
      await fe.ready;

      axios.get.mockResolvedValue({ data: {} });

      await fe.load("https://example.com/model.json");

      expect(fe.isTrained).toBe(true);
    });

    it("handles missing metadata gracefully", async () => {
      const fe = new Mobilenet();
      await fe.ready;

      axios.get.mockRejectedValue(new Error("Not found"));

      await fe.load("https://example.com/model.json");

      expect(fe.isTrained).toBe(true);
      expect(warnSpy).toHaveBeenCalledWith(
        expect.stringContaining("Could not load metadata")
      );
    });

    it("clears trainingData after loading", async () => {
      const fe = new Mobilenet();
      await fe.ready;
      fe.trainingData = [
        { features: new Float32Array([0.1, 0.2]), label: "cat" },
      ];

      axios.get.mockResolvedValue({
        data: {
          labelIndex: ["cat", "dog"],
          task: "classification",
        },
      });

      await fe.load("https://example.com/model.json");

      expect(fe.trainingData.length).toBe(0);
    });

    it("supports callback parameter", async () => {
      const fe = new Mobilenet();
      await fe.ready;

      axios.get.mockResolvedValue({
        data: {
          labelIndex: [],
          task: "classification",
        },
      });

      const callback = jest.fn();
      await fe.load("https://example.com/model.json", callback);

      expect(callback).toHaveBeenCalled();
    });

    it("loads model from file array", async () => {
      const fe = new Mobilenet();
      await fe.ready;

      const mockModelFile = new File(["model"], "model.json");
      const mockWeightsFile = new File(["weights"], "model.weights.bin");
      const fileList = [mockModelFile, mockWeightsFile];

      await fe.load(fileList);

      expect(tf.loadLayersModel).toHaveBeenCalled();
    });

    it("throws if model.json not found in files", async () => {
      const fe = new Mobilenet();
      await fe.ready;

      const mockWeightsFile = new File(["weights"], "model.weights.bin");
      const fileList = [mockWeightsFile];

      await expect(fe.load(fileList)).rejects.toThrow(
        /model.json file not found/
      );
    });

    it("restores task from loaded metadata", async () => {
      const fe = new Mobilenet({ task: "classification" });
      await fe.ready;

      axios.get.mockResolvedValue({
        data: {
          labelIndex: [],
          task: "regression",
        },
      });

      await fe.load("https://example.com/model.json");

      expect(fe.config.task).toBe("regression");
    });
  });
});
