---
date: 2026-12-31
authors:
  - anoushkagupta
---

# 10,000 Ways That Won't Work

> "I have not failed. I've just found 10,000 ways that won't work." - Thomas A. Edison

There's a reason cartoon scientists are often surrounded by exploding cauldrons - experiments don't always end up working the first time. LOAF's first round didn't go exactly to plan.

<!-- more -->

## Where we started

The goal of LOAF is to build a better weather model that provides hyperlocal forecasting results without needing stations nearby. We started by basing our model on *Local Off-Grid Weather Forecasting with Multi-Modal Earth Observation Data*, a study by MIT's Earth Intelligence Lab. The study provided a foundation for a model that worked, but our goal was to expand forecasting ability to new locations in a way that would translate easily to open source.

## What we found

We started by standing up our own region config, pulling station observations from five nearby airports and gridded forecasts from NOAA's HRRR model, and pointed our port of the paper's architecture at it.

But then we ran into an issue: the model results were ... fine. Despite rigorous finetuning, improving parameters, adding new variables, and trying different models, the accuracy only hit slightly better than random. After analyzing why, we guessed that the study's accuracy was partially due to having hundreds of stations to pull data from. Ours had five, and even increasing the count to ~25 didn't lead to substantially better results.

## What we learned

More stations felt like the obvious fix, so we tested it - and growing our station count five times over barely moved the needle. That ruled out the tidy explanation and forced us to actually dig into the model itself instead of just feeding it more data.

What we found was a single line borrowed wholesale from the original paper: a normalization step that averages each signal across every station in the graph. With hundreds of stations, that's a reasonable way to keep any one station from dominating. With five - or twenty-five - it was quietly erasing the one thing we needed most: the shared regional wind pattern our gridded forecast data was supposed to be contributing in the first place. The model wasn't underfed. It was being told to forget the forecast the moment it arrived.

Turning that one line off moved our skill score (how much better we do than just assuming tomorrow looks like today) from 0.37 to 0.44, and dropped our wind-speed error from about 2.49 m/s down to 2.35 m/s. Same five stations, same architecture, same everything else. The lesson wasn't "we need more data" - it was "check whether the model is actually using the data it already has before assuming it needs more."

## Where we go from here

A few things are next:

- **Keep an eye on NOAA's next-gen model:** HRRR's successor, RRFS, uses the same resolution and the same data pipeline we already have, just with a longer forecast window.
- **Consider leaning on a pretrained model:** if we're stuck with a smaller station set, training a network from scratch on that little data may never be the most sample-efficient path. Fine-tuning something already trained on global weather data, and keeping only a small correction step running locally, might get us further.

None of this makes the cauldron stop exploding. It just means we're starting to recognize which bangs are the interesting ones.
