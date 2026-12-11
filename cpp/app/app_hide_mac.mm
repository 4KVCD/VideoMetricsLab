// app_hide.h on macOS.
#import <AppKit/AppKit.h>

#include "app_hide.h"

namespace vml::app {

struct AppHideWatch::Impl {
    id observer;
};

AppHideWatch::AppHideWatch(std::function<void()> hidden) : impl_(std::make_unique<Impl>()) {
    // No queue: called as it is posted, on the main thread.
    impl_->observer = [[NSNotificationCenter defaultCenter] addObserverForName:NSApplicationDidHideNotification
                                                                        object:nil
                                                                         queue:nil
                                                                    usingBlock:^(NSNotification*) {
                                                                      hidden();
                                                                    }];
}

AppHideWatch::~AppHideWatch() {
    [[NSNotificationCenter defaultCenter] removeObserver:impl_->observer];
}

}  // namespace vml::app
