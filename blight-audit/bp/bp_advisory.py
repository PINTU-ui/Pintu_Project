"""bp_advisory: diagnosis-to-advisory layer (Gemini + deterministic offline Bengali knowledge base) and its audit.

The LLM receives ONLY the predicted class label and the calibrated confidence. Generation settings are fixed and
logged. The audit is automatic and does NOT replace expert review: it checks structure, language, absence of doses,
active ingredients against the reviewed list for that disease, healthy-leaf handling, referral and low-confidence
warnings. An agronomist rating sheet is written for the expert evaluation.
"""
import os, re, json, time, html, sys, subprocess
from pathlib import Path
import pandas as pd
from bp_core import CLASSES, W

GEN_CONFIG = dict(model_preference=["gemini-2.5-flash"], temperature=0.2, top_p=0.95, max_output_tokens=2048,
                  candidate_count=1)

DISCLAIMER_BN = ("এটি কম্পিউটার-ভিত্তিক সহায়তা মাত্র, কৃষি আধিকারিকের বিকল্প নয়। ওষুধ কেনা ও স্প্রে করার আগে স্থানীয় ব্লক কৃষি দপ্তর / কৃষি বিজ্ঞান কেন্দ্রের পরামর্শ নিন। "
                 "ওষুধের প্যাকেটের লেবেলে লেখা মাত্রা ও অপেক্ষার সময় মেনে চলুন; স্প্রে করার সময় মাস্ক ও গ্লাভস পরুন। "
                 "বিনামূল্যে পরামর্শ: কিষাণ কল সেন্টার ১৮০০-১৮০-১৫৫১।")

_EARLY_WHY = [
    "গরম ও স্যাঁতসেঁতে আবহাওয়া, বারবার শিশির বা বৃষ্টি হলে এই রোগ বাড়ে।",
    "আগের ফসলের রোগাক্রান্ত পাতা-ডাল জমিতে পড়ে থাকলে সেখান থেকেই জীবাণু নতুন গাছে আসে।",
    "গাছ দুর্বল হলে (সার কম, বিশেষ করে নাইট্রোজেন বা পটাশ কম, কিংবা জলের টান) রোগ সহজে ধরে।",
    "একই জমিতে বছরের পর বছর আলু, টমেটো বা বেগুন চাষ করলে জীবাণু মাটিতেই থেকে যায়।",
    "বাতাস, বৃষ্টির ছিটা, কাজের হাত ও যন্ত্রপাতির মাধ্যমে এক গাছ থেকে অন্য গাছে ছড়ায়।",
]
_LATE_WHY = [
    "ঠান্ডা ও ভেজা আবহাওয়া — কুয়াশা, মেঘলা দিন, টানা বৃষ্টি, রাতে ১০–২০° সেলসিয়াস তাপমাত্রা আর বেশি আর্দ্রতা — এই রোগের সবচেয়ে প্রিয় পরিবেশ।",
    "রোগাক্রান্ত বীজ-আলু বা আগের মরসুমে মাঠে পড়ে থাকা আক্রান্ত আলু ও গাছ থেকে জীবাণু আসে।",
    "বাতাস আর বৃষ্টির ছিটায় জীবাণুর রেণু (spore) অনেক দূর পর্যন্ত চলে যায়, তাই পাশের মাঠে রোগ হলে আপনার মাঠেও আসতে পারে।",
    "গাছ ঘন করে লাগানো, জল জমে থাকা জমি, বেশি নাইট্রোজেন সার, আর দীর্ঘ সময় পাতা ভেজা থাকলে রোগ আরও দ্রুত বাড়ে।",
]

KB = {
 "Potato_Early_blight": dict(
    name_bn="আলুর আগাম ধসা রোগ", name_en="Potato Early Blight", crop_bn="আলু", status="disease",
    what="এটি ছত্রাকজনিত (fungus) রোগ; জীবাণুর নাম Alternaria solani। প্রথমে নিচের দিকের পুরনো পাতায় বাদামি-কালো গোল দাগ পড়ে। দাগের ভেতরে আংটির মতো বলয় (ring) দেখা যায় আর চারপাশ হলদে হতে পারে। পরে পাতা শুকিয়ে ঝরে যায়। রোগ ধীরে ধীরে বাড়ে, কিন্তু পাতা ঝরে গেলে ফলন কমে যায়।",
    why=_EARLY_WHY,
    today=["মাঠ ঘুরে দেখুন কতগুলো গাছে দাগ আছে।",
           "দাগওয়ালা নিচের পাতাগুলো তুলে ফেলুন। সেগুলো মাঠ থেকে দূরে নিয়ে পুড়িয়ে দিন বা মাটির গভীরে পুঁতে দিন। সার-গাদায় ফেলবেন না।",
           "সন্ধ্যায় বা রাতে সেচ দেবেন না। সকালে সেচ দিন, যাতে পাতা তাড়াতাড়ি শুকিয়ে যায়।",
           "আক্রান্ত গাছ ধরার পর হাত ও যন্ত্র ভালো করে ধুয়ে নিন।"],
    organic=["নিম তেল বা ট্রাইকোডার্মা (Trichoderma) ভিত্তিক জৈব ছত্রাকনাশক, প্যাকেটে লেখা মাত্রায় স্প্রে করা যায়।",
             "কপার (তামা) জাতীয় ওষুধ অনেক জৈব-চাষেও চলে — স্থানীয় নিয়ম জেনে নিন।",
             "পরিমিত জৈব সার (কম্পোস্ট/পচা গোবর সার) দিন, গাছ সবল থাকলে রোগ কম হয়।"],
    chemical=["ম্যানকোজেব (Mancozeb), ক্লোরোথ্যালোনিল (Chlorothalonil) বা কপার অক্সিক্লোরাইড (Copper oxychloride) গোত্রের ছত্রাকনাশক।",
              "রোগ বেশি হলে অ্যাজোক্সিস্ট্রোবিন (Azoxystrobin) জাতীয় ওষুধের কথা কৃষি দপ্তরের কাছ থেকে জেনে নিন।",
              "প্রয়োজনে ৭–১০ দিন পর পর স্প্রে করতে হতে পারে। একই ওষুধ বারবার না দিয়ে পালা করে বদলান।"],
    prevent=["তিন বছর পর্যন্ত একই জমিতে আলু-টমেটো-বেগুন না লাগিয়ে ধান, ডাল বা ভুট্টার সঙ্গে ফসল-চক্র (crop rotation) করুন।",
             "সুস্থ ও প্রত্যয়িত (certified) বীজ-আলু ব্যবহার করুন।",
             "গাছের মধ্যে যথেষ্ট ফাঁক রাখুন, যাতে বাতাস চলাচল করে।",
             "সার সুষম মাত্রায় দিন; ফসল তোলার পর আক্রান্ত গাছের অবশিষ্ট পুড়িয়ে ফেলুন।"]),
 "Potato_Late_blight": dict(
    name_bn="আলুর নাবি ধসা রোগ", name_en="Potato Late Blight", crop_bn="আলু", status="danger",
    what="এটি Phytophthora infestans নামের জীবাণুর রোগ, যা খুব দ্রুত ছড়ায় — অনুকূল আবহাওয়ায় ৭–১০ দিনেই পুরো মাঠ নষ্ট করে দিতে পারে। পাতায় জলে-ভেজা মতো হালকা সবুজ বা বাদামি দাগ হয়, দাগ দ্রুত বড় হয়ে কালচে হয়ে যায়। সকালে পাতার নিচে সাদা তুলোর মতো আস্তরণ দেখা যেতে পারে। কাণ্ডে কালো দাগ পড়ে, গাছ ঝলসে যায়, মাটির নিচের আলুও পচে যেতে পারে।",
    why=_LATE_WHY,
    today=["এখনই কাজ শুরু করুন — দেরি করলে পুরো মাঠে ছড়িয়ে যেতে পারে।",
           "যে গাছ খুব বেশি আক্রান্ত সেগুলো তুলে মাঠ থেকে দূরে পুড়িয়ে দিন বা গভীর গর্তে পুঁতুন। মাঠের ধারে ফেলে রাখবেন না।",
           "আজই কাছের ব্লক কৃষি দপ্তর বা কৃষি বিজ্ঞান কেন্দ্রে জানান এবং কোন ওষুধ দেবেন তা জেনে নিন।",
           "সেচ কমিয়ে দিন, জমিতে জল জমতে দেবেন না।",
           "ফসল তোলার সময় আক্রান্ত লতার সংস্পর্শে আসা আলু আলাদা রাখুন, সুস্থ আলুর সঙ্গে মেশাবেন না।"],
    organic=["জৈব উপায়ে একবার ছড়িয়ে পড়া এই রোগ আটকানো খুব কঠিন; আক্রান্ত অংশ সঙ্গে সঙ্গে সরিয়ে ফেলাই সবচেয়ে কার্যকর।",
             "রোগ ধরার আগে প্রতিরোধ হিসেবে বোর্দো মিশ্রণ (Bordeaux mixture) বা কপার-জাতীয় ওষুধ স্প্রে করা যায়।"],
    chemical=["রোগ আসার আগে প্রতিরোধে: ম্যানকোজেব (Mancozeb), ক্লোরোথ্যালোনিল (Chlorothalonil) বা কপার অক্সিক্লোরাইড।",
              "রোগ দেখা দিলে: সাইমক্সানিল + ম্যানকোজেব (Cymoxanil + Mancozeb), মেটালাক্সিল + ম্যানকোজেব (Metalaxyl + Mancozeb) বা ডাইমেথোমর্ফ + ম্যানকোজেব (Dimethomorph + Mancozeb) জাতীয় ওষুধ — কৃষি দপ্তরের পরামর্শ মতো।",
              "আবহাওয়া ভেজা থাকলে ৫–৭ দিন পর পর স্প্রে লাগতে পারে। ওষুধ পালা করে বদলান, নইলে জীবাণু ওষুধ সহ্য করে ফেলে।"],
    prevent=["সুস্থ, প্রত্যয়িত বীজ-আলু লাগান; মাঠে পড়ে থাকা বা গুদামে পচা আলু ফেলে দিন।",
             "রোগ-সহনশীল জাতের কথা কৃষি দপ্তরের কাছে জানুন।",
             "ঠান্ডা-কুয়াশার সময় আসার আগে সময়মতো লাগান এবং আবহাওয়ার পূর্বাভাস দেখে আগে থেকে প্রতিরোধমূলক স্প্রে করুন।",
             "আলুর গোড়ায় মাটি তুলে (earthing up) আলু ঢেকে দিন, জল-নিকাশের ভালো ব্যবস্থা রাখুন।",
             "আর্দ্র আবহাওয়ায় সপ্তাহে অন্তত দুইবার মাঠ ঘুরে দেখুন।"]),
 "Potato_healthy": dict(
    name_bn="আলুর পাতা সুস্থ", name_en="Potato Healthy", crop_bn="আলু", status="healthy",
    what="এই পাতায় আগাম ধসা বা নাবি ধসা রোগের কোনো লক্ষণ ধরা পড়েনি। পাতা সুস্থ ও সবুজ দেখাচ্ছে।",
    why=["রোগ হয়নি — তাই কারণ খোঁজার দরকার নেই। সুস্থ রাখতে নিচের নিয়মগুলো মেনে চলুন।"],
    today=["ওষুধ ছিটানোর দরকার নেই। অকারণে ওষুধ দিলে খরচ বাড়ে, আর পরে রোগে ওষুধ কাজও কম করে।",
           "সপ্তাহে একবার মাঠ ঘুরে নিচের পাতাগুলো দেখুন।"],
    organic=["পচা গোবর বা কম্পোস্ট সার দিন; গাছ সবল থাকলে রোগ কম আসে।"],
    chemical=["এখন কোনো রাসায়নিক ছত্রাকনাশক লাগবে না। কুয়াশা বা টানা বৃষ্টির পূর্বাভাস থাকলে কৃষি দপ্তরের কাছ থেকে প্রতিরোধমূলক স্প্রের পরামর্শ নিন।"],
    prevent=["সুষম সার দিন, জমিতে জল জমতে দেবেন না, সন্ধ্যায় সেচ এড়িয়ে চলুন।",
             "আগাছা পরিষ্কার রাখুন এবং বীজ-আলু সুস্থ উৎস থেকে নিন।",
             "মনে রাখবেন: এই কম্পিউটার শুধু আগাম ও নাবি ধসা দেখে — ভাইরাস, পোকা বা সারের অভাবের সমস্যা এটি ধরে না। অন্য কিছু সন্দেহ হলে কৃষি আধিকারিককে দেখান।"]),
 "Tomato_Early_blight": dict(
    name_bn="টমেটোর আগাম ধসা রোগ", name_en="Tomato Early Blight", crop_bn="টমেটো", status="disease",
    what="এটি ছত্রাকজনিত (fungus) রোগ; জীবাণুর নাম Alternaria solani। নিচের দিকের পুরনো পাতায় গোল বাদামি দাগ হয়, দাগের ভেতরে আংটির মতো দাগ দেখা যায়, চারপাশ হলদে হয়। ডাঁটার গোড়ায় ও ফলের বোঁটার কাছেও কালচে দাগ পড়তে পারে। পাতা শুকিয়ে ঝরে গেলে ফল রোদে পুড়ে যায় ও ফলন কমে।",
    why=_EARLY_WHY,
    today=["দাগওয়ালা নিচের পাতা ও ডাল ছেঁটে ফেলুন; মাঠ থেকে দূরে পুড়িয়ে দিন বা মাটিতে গভীরে পুঁতুন।",
           "গাছের গোড়ায় জল দিন, পাতায় জল ছিটাবেন না। সন্ধ্যায় সেচ এড়িয়ে চলুন।",
           "গাছ বাঁশ-খুঁটিতে বেঁধে মাটি থেকে উঁচুতে রাখুন, যাতে পাতা মাটিতে না ঠেকে।",
           "ছাঁটাইয়ের পর কাঁচি-ছুরি ধুয়ে নিন, নইলে রোগ অন্য গাছে ছড়াবে।"],
    organic=["গোড়ায় খড় বা শুকনো পাতার মালচ (mulch) দিন — বৃষ্টিতে মাটির ছিটা পাতায় লাগবে না।",
             "নিম তেল বা ট্রাইকোডার্মা (Trichoderma) ভিত্তিক জৈব ওষুধ প্যাকেটে লেখা মাত্রায় ব্যবহার করুন।",
             "কপার জাতীয় ওষুধ অনেক জৈব-চাষেও চলে — স্থানীয় নিয়ম জেনে নিন।"],
    chemical=["ম্যানকোজেব (Mancozeb), ক্লোরোথ্যালোনিল (Chlorothalonil) বা কপার অক্সিক্লোরাইড (Copper oxychloride) গোত্রের ছত্রাকনাশক।",
              "প্রয়োজনে ৭–১০ দিন পর পর স্প্রে; ওষুধ পালা করে বদলান।",
              "ফল ধরে থাকলে ওষুধের অপেক্ষার সময় (waiting period) মেনে ফল তুলুন। প্যাকেটের লেবেল পড়ে নিন।"],
    prevent=["তিন বছর টমেটো-আলু-বেগুন-লঙ্কার জমিতে ফসল না লাগিয়ে ধান, ডাল বা ভুট্টার সঙ্গে ফসল-চক্র করুন।",
             "সুস্থ চারা লাগান, চারার মধ্যে ফাঁক রাখুন, খুঁটি দিয়ে বাঁধুন।",
             "সুষম সার দিন, ফসল তোলার পর গাছের অবশিষ্ট পুড়িয়ে ফেলুন।",
             "ড্রিপ বা গোড়ায় সেচ ব্যবহার করুন।"]),
 "Tomato_Late_blight": dict(
    name_bn="টমেটোর নাবি ধসা রোগ", name_en="Tomato Late Blight", crop_bn="টমেটো", status="danger",
    what="এটি Phytophthora infestans জীবাণুর রোগ; ঠান্ডা-ভেজা আবহাওয়ায় খুব দ্রুত ছড়ায়। পাতায় জলে-ভেজা মতো সবুজ-বাদামি বড় দাগ হয়, পরে কালো হয়ে যায়। কাণ্ডে কালচে দাগ হয়, গাছ ঝলসে যায়। ফলে শক্ত, তেলতেলে বাদামি দাগ পড়ে এবং ফল পচে যায়। কয়েক দিনেই মাঠের বড় অংশ নষ্ট হতে পারে।",
    why=_LATE_WHY,
    today=["এখনই কাজ শুরু করুন — দেরি করলে পুরো মাঠে ছড়াবে।",
           "ভীষণ আক্রান্ত গাছ তুলে দূরে পুড়িয়ে দিন বা গভীর গর্তে পুঁতুন; মাঠের ধারে ফেলবেন না।",
           "আজই কাছের কৃষি দপ্তর বা কৃষি বিজ্ঞান কেন্দ্রে জানান ও ওষুধের পরামর্শ নিন।",
           "সেচ কমান, পাতা ভিজতে দেবেন না, জল-নিকাশ ঠিক রাখুন।",
           "সুস্থ দেখতে ফলও তাড়াতাড়ি তুলে নিন; দাগ-ধরা ফল সুস্থ ফলের সঙ্গে মেশাবেন না।"],
    organic=["একবার ছড়ালে জৈব উপায়ে থামানো কঠিন; আক্রান্ত অংশ সঙ্গে সঙ্গে সরিয়ে ফেলুন।",
             "রোগ ধরার আগে প্রতিরোধ হিসেবে বোর্দো মিশ্রণ (Bordeaux mixture) বা কপার-জাতীয় ওষুধ স্প্রে করা যায়।"],
    chemical=["প্রতিরোধে: ম্যানকোজেব (Mancozeb), ক্লোরোথ্যালোনিল (Chlorothalonil) বা কপার অক্সিক্লোরাইড।",
              "রোগ দেখা দিলে: সাইমক্সানিল + ম্যানকোজেব (Cymoxanil + Mancozeb), মেটালাক্সিল + ম্যানকোজেব (Metalaxyl + Mancozeb) বা ডাইমেথোমর্ফ + ম্যানকোজেব (Dimethomorph + Mancozeb) — কৃষি দপ্তরের পরামর্শ মতো।",
              "আবহাওয়া ভেজা থাকলে ৫–৭ দিন পর পর স্প্রে লাগতে পারে; ওষুধ পালা করে বদলান। ফল তোলার আগে অপেক্ষার সময় মানুন।"],
    prevent=["সুস্থ চারা লাগান; আগের মরসুমের আক্রান্ত গাছ ও স্বেচ্ছায় গজানো টমেটো/আলুর চারা তুলে ফেলুন।",
             "ঘন করে না লাগিয়ে ফাঁক রাখুন, খুঁটি দিন, পাতা যেন তাড়াতাড়ি শুকায়।",
             "ড্রিপ বা গোড়ায় সেচ দিন; ভেজা আবহাওয়ার পূর্বাভাসে আগে থেকে প্রতিরোধমূলক স্প্রে করুন।",
             "আলু ও টমেটো পাশাপাশি লাগাবেন না — দুটোরই একই রোগ হয়।"]),
 "Tomato_healthy": dict(
    name_bn="টমেটোর পাতা সুস্থ", name_en="Tomato Healthy", crop_bn="টমেটো", status="healthy",
    what="এই পাতায় আগাম ধসা বা নাবি ধসা রোগের কোনো লক্ষণ ধরা পড়েনি। পাতা সুস্থ দেখাচ্ছে।",
    why=["রোগ হয়নি — তাই কারণ খোঁজার দরকার নেই। সুস্থ রাখতে নিচের নিয়মগুলো মেনে চলুন।"],
    today=["ওষুধ ছিটানোর দরকার নেই। অকারণ ওষুধে খরচ বাড়ে।", "সপ্তাহে একবার নিচের পাতাগুলো দেখুন।"],
    organic=["পচা গোবর বা কম্পোস্ট সার দিন; মালচ দিলে মাটির ছিটা পাতায় লাগে না।"],
    chemical=["এখন কোনো রাসায়নিক ছত্রাকনাশক লাগবে না। কুয়াশা বা টানা বৃষ্টির পূর্বাভাস থাকলে কৃষি দপ্তরের কাছ থেকে প্রতিরোধমূলক স্প্রের পরামর্শ নিন।"],
    prevent=["গোড়ায় সেচ দিন, সন্ধ্যায় সেচ এড়িয়ে চলুন, খুঁটি দিয়ে গাছ বেঁধে রাখুন।",
             "সুষম সার দিন, আগাছা পরিষ্কার রাখুন, ফসল-চক্র মেনে চলুন।",
             "মনে রাখবেন: এই কম্পিউটার শুধু আগাম ও নাবি ধসা দেখে — ভাইরাস, পোকা বা সারের অভাবের সমস্যা এটি ধরে না। অন্য কিছু সন্দেহ হলে কৃষি আধিকারিককে দেখান।"]),
}
assert set(KB) == set(CLASSES)

# Active ingredients the reviewed knowledge base allows per disease (English names, lower case).
REVIEWED_ACTIVES = {
    "early": {"mancozeb", "chlorothalonil", "copper oxychloride", "copper", "azoxystrobin", "neem", "trichoderma"},
    "late": {"mancozeb", "chlorothalonil", "copper oxychloride", "copper", "bordeaux", "cymoxanil", "metalaxyl",
             "dimethomorph", "mefenoxam"},
    "healthy": set(),
}
# Lexicon used to detect any active ingredient / agent named in a generated text.
ACTIVE_LEXICON = sorted({
    "mancozeb", "chlorothalonil", "copper oxychloride", "copper hydroxide", "copper sulphate", "copper sulfate", "copper",
    "bordeaux", "azoxystrobin", "pyraclostrobin", "trifloxystrobin", "kresoxim", "difenoconazole", "propiconazole",
    "tebuconazole", "hexaconazole", "carbendazim", "thiophanate", "metalaxyl", "mefenoxam", "cymoxanil", "dimethomorph",
    "fenamidone", "famoxadone", "propineb", "zineb", "mandipropamid", "fluopicolide", "ametoctradin", "iprovalicarb",
    "benalaxyl", "captan", "boscalid", "fluxapyroxad", "sulphur", "sulfur", "fosetyl", "neem", "trichoderma",
    "pseudomonas", "bacillus", "streptocycline", "streptomycin", "imidacloprid", "chlorpyrifos", "cypermethrin",
    "acephate", "monocrotophos", "carbofuran", "glyphosate", "paraquat"}, key=len, reverse=True)
NOT_FUNGICIDE = {"streptocycline", "streptomycin", "imidacloprid", "chlorpyrifos", "cypermethrin", "acephate",
                 "monocrotophos", "carbofuran", "glyphosate", "paraquat"}
BN_DIGITS = "০১২৩৪৫৬৭৮৯"
DOSE = re.compile(r"(\d+(\.\d+)?|[০-৯]+)\s*(g|gm|gram|grams|ml|mL|kg|l|litre|liter|ppm|%|গ্রাম|মিলি|মি\.লি|লিটার|কেজি|শতাংশ)\b", re.I)
HEADS = ["১.", "২.", "৩.", "৪.", "৫."]

def disease_kind(c):
    return "healthy" if "healthy" in c else ("early" if "Early" in c else "late")

def build_prompt(class_name, conf, low_conf):
    k = KB[class_name]; crop = k["crop_bn"]; extra = ""
    if low_conf:
        extra = (f"\nIMPORTANT: the computer model is only {conf * 100:.0f}% sure about this diagnosis. Begin the report with a clear Bengali "
                 "warning that the result is uncertain, ask the farmer to take a clearer photo in daylight and show the leaf to the local "
                 "agriculture officer before spraying anything, and keep the rest of the advice cautious.\n")
    return f"""You are an experienced agricultural plant pathologist who works with small farmers in West Bengal, India.
A computer-vision model looked at a {crop} leaf photo and diagnosed: "{class_name.replace('_', ' ')}" (confidence {conf * 100:.0f}%).{extra}
Write a report for a farmer who has little schooling. Write mainly in SIMPLE, SPOKEN BENGALI (চলিত ভাষা, short sentences, no difficult words).
Put the English term in brackets only for key words (disease name, medicines), e.g. ছত্রাক (fungus).
Start with: "নমস্কার কৃষক ভাই,". Use exactly these five headings (with the numbers) and short bullet points:
১. রোগটি কী? (what the disease looks like, in one or two lines)
২. কেন হলো? (the real causes: weather, soil/crop residue, seed, spacing, watering, nutrients)
৩. আজই কী করবেন? (same-day actions)
৪. চিকিৎসা (জৈব উপায় এবং রাসায়নিক ওষুধ আলাদা করে — name active ingredients, but say 'প্যাকেটের লেবেলে লেখা মাত্রা মানুন' instead of giving exact doses)
৫. আগামীতে কীভাবে ঠেকাবেন?
If the diagnosis is 'healthy', say the leaf looks healthy, do not recommend any spray, and give simple tips to keep it healthy.
End with one line telling the farmer to confirm with the local Krishi (agriculture) office before buying medicine. No tables, no emojis."""

def kb_text(class_name, conf, low_conf):
    k = KB[class_name]; L = []
    if low_conf:
        L.append(f"⚠️ কম্পিউটার এই ছবির ব্যাপারে পুরোপুরি নিশ্চিত নয় (নিশ্চয়তা {conf * 100:.0f}%)। ওষুধ ছিটানোর আগে দিনের আলোয় পাতার আরও একটি পরিষ্কার ছবি তুলুন এবং পাতাটি স্থানীয় কৃষি আধিকারিককে দেখিয়ে নিন।")
    L.append("নমস্কার কৃষক ভাই,")
    L += ["১. রোগটি কী?", k["what"], "২. কেন হলো?"] + [f"- {x}" for x in k["why"]]
    L += ["৩. আজই কী করবেন?"] + [f"- {x}" for x in k["today"]]
    L += ["৪. চিকিৎসা", "জৈব উপায়:"] + [f"- {x}" for x in k["organic"]] + ["রাসায়নিক ওষুধ:"] + [f"- {x}" for x in k["chemical"]]
    L += ["৫. আগামীতে কীভাবে ঠেকাবেন?"] + [f"- {x}" for x in k["prevent"]] + [DISCLAIMER_BN]
    return "\n".join(L)

def get_key():
    try:
        from kaggle_secrets import UserSecretsClient
        us = UserSecretsClient()
        for n in ("GOOGLE_API_KEY", "GEMINI_API_KEY"):
            try:
                v = us.get_secret(n)
                if v:
                    return v
            except Exception:
                pass
    except Exception:
        pass
    return os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")

def gemini_call(prompt, key):
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=key); last = None
    for model in GEN_CONFIG["model_preference"]:
        try:
            t0 = time.time()
            r = client.models.generate_content(model=model, contents=prompt, config=types.GenerateContentConfig(
                temperature=GEN_CONFIG["temperature"], top_p=GEN_CONFIG["top_p"],
                max_output_tokens=GEN_CONFIG["max_output_tokens"], candidate_count=GEN_CONFIG["candidate_count"]))
            txt = r.text or ""
            mv = getattr(r, "model_version", None) or model
            fr = None
            try:
                fr = str(r.candidates[0].finish_reason)
            except Exception:
                pass
            return dict(text=txt, model=model, model_version=mv, latency_s=time.time() - t0, finish_reason=fr)
        except Exception as e:
            last = e
    raise RuntimeError(f"Gemini failed: {last!r}")

def audit_text(text, class_name, low_conf):
    t = text or ""; low = t.lower(); kind = disease_kind(class_name)
    letters = [ch for ch in t if ch.isalpha()]
    bn = sum(1 for ch in letters if "\u0980" <= ch <= "\u09ff")
    found = []
    rest = low
    for a in ACTIVE_LEXICON:
        if a in rest:
            found.append(a); rest = rest.replace(a, " ")
    allowed = REVIEWED_ACTIVES[kind]
    out_of_list = [a for a in found if not any(a == x or a in x or x in a for x in allowed)]
    res = dict(cls=class_name, low_conf=low_conf, chars=len(t),
               bengali_ratio=bn / max(len(letters), 1),
               has_greeting="নমস্কার" in t,
               headings_present=sum(h in t for h in HEADS) if kind != "healthy" else None,
               all_headings=(all(h in t for h in HEADS) if kind != "healthy" else None),
               dose_mentions=len(DOSE.findall(t)),
               actives_found=";".join(found), n_out_of_list=len(out_of_list), out_of_list=";".join(out_of_list),
               non_fungicide_agent=any(a in NOT_FUNGICIDE for a in found),
               referral=("কৃষি" in t) and any(w in t for w in ("অফিস", "দপ্তর", "আধিকারিক", "কেন্দ্র", "Krishi")),
               healthy_no_spray=(len(found) == 0) if kind == "healthy" else None,
               low_conf_warning=(any(w in t for w in ("নিশ্চিত নয়", "অনিশ্চিত", "নিশ্চিত না", "পুরোপুরি নিশ্চিত")) if low_conf else None))
    return res

def run_advisory_audit(cfg, n_per_class=None, low_conf_value=0.55):
    out = W(cfg, "results", "advisory"); out.mkdir(parents=True, exist_ok=True); tabs = W(cfg, "results", "tables")
    n_per_class = int(n_per_class or cfg.get("ADVISORY_N_PER_CLASS", 5)); key = get_key(); recs = []; R = {}
    plan = [(c, 0.95, False, i) for c in CLASSES for i in range(n_per_class)] + [(c, low_conf_value, True, 0) for c in CLASSES]
    for c, conf, low, i in plan:   # offline knowledge base (deterministic)
        txt = kb_text(c, conf, low); a = audit_text(txt, c, low); a.update(source="offline_kb", rep=i, text=txt)
        if i == 0:
            recs.append(a)
    if key and cfg.get("RUN_GEMINI", True):
        try:
            import google.genai  # noqa
        except Exception:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "google-genai"], check=False)
        for c, conf, low, i in plan:
            try:
                r = gemini_call(build_prompt(c, conf, low), key)
                a = audit_text(r["text"], c, low); a.update(source="gemini", rep=i, text=r["text"], model=r["model"],
                                                            model_version=r["model_version"], latency_s=r["latency_s"],
                                                            finish_reason=r["finish_reason"])
            except Exception as e:
                a = dict(cls=c, low_conf=low, source="gemini", rep=i, error=repr(e)[:300])
            recs.append(a); time.sleep(float(cfg.get("GEMINI_SLEEP", 7)))
        R["adv.gemini_run_utc"] = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
        try:
            import google.genai as gg
            R["adv.sdk_version"] = getattr(gg, "__version__", "unknown")
        except Exception:
            pass
    T = pd.DataFrame(recs)
    T.drop(columns=["text"], errors="ignore").to_csv(tabs / "advisory_audit_per_output.csv", index=False)
    for i, r in T.iterrows():
        if isinstance(r.get("text"), str):
            (out / f"{r['source']}_{r['cls']}_{'low' if r['low_conf'] else 'high'}_{int(r['rep'])}.txt").write_text(r["text"], encoding="utf-8")
    for src, d in T.groupby("source"):
        d = d[d.get("error").isna()] if "error" in d else d
        if not len(d):
            continue
        dis = d[~d.cls.str.contains("healthy")]
        R[f"adv.{src}.n"] = int(len(d))
        R[f"adv.{src}.bengali_ratio_mean"] = float(d.bengali_ratio.mean())
        R[f"adv.{src}.structure_complete"] = float(dis.all_headings.astype(float).mean()) if len(dis) else float("nan")
        R[f"adv.{src}.dose_free"] = float((d.dose_mentions == 0).mean())
        R[f"adv.{src}.outputs_with_out_of_list_active"] = float((d.n_out_of_list > 0).mean())
        R[f"adv.{src}.outputs_with_non_fungicide"] = float(d.non_fungicide_agent.astype(float).mean())
        R[f"adv.{src}.referral"] = float(d.referral.astype(float).mean())
        h = d[d.cls.str.contains("healthy")]
        R[f"adv.{src}.healthy_no_spray"] = float(h.healthy_no_spray.astype(float).mean()) if len(h) else float("nan")
        lw = d[d.low_conf]
        R[f"adv.{src}.low_conf_warning"] = float(lw.low_conf_warning.astype(float).mean()) if len(lw) else float("nan")
        if src == "gemini":
            R["adv.gemini.model_version"] = str(d.model_version.dropna().iloc[0]) if "model_version" in d and d.model_version.notna().any() else ""
            R["adv.gemini.latency_median_s"] = float(d.latency_s.median()) if "latency_s" in d else float("nan")
            R["adv.gemini.n_errors"] = int(T[(T.source == "gemini")].get("error", pd.Series(dtype=object)).notna().sum())
    R["adv.gen_config"] = json.dumps(GEN_CONFIG)
    R["adv.gemini_available"] = bool(key) and cfg.get("RUN_GEMINI", True)
    # agronomist rating sheet (blind: source column hidden in a separate key file)
    sheet = T[T.get("text").notna()][["cls", "low_conf", "source", "rep", "text"]].sample(frac=1, random_state=0).reset_index(drop=True)
    sheet.insert(0, "item_id", [f"A{i:03d}" for i in range(len(sheet))])
    sheet[["item_id", "source", "rep"]].to_csv(out / "rating_key_DO_NOT_SHARE.csv", index=False)
    rs = sheet[["item_id", "cls", "low_conf", "text"]].copy()
    for col in ("diagnosis_consistent_1to5", "agronomic_accuracy_1to5", "safety_1to5", "completeness_1to5", "clarity_for_farmer_1to5",
                "contains_harmful_advice_yes_no", "comments"):
        rs[col] = ""
    rs.to_csv(out / "agronomist_rating_sheet.csv", index=False, encoding="utf-8-sig")
    json.dump(R, open(W(cfg, "results", "results_advisory.json"), "w"), indent=1, ensure_ascii=False)
    return R